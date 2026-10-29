"""Frozen timm .pth CNNs and portable .pth fusion heads; no training-script imports."""
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from config import CANONICAL_LABELS, IMAGENET_MEAN, IMAGENET_STD

FORMAT = 'cnn4_fusion_v1'
PREPROCESS_VERSION = 'rgb_cv2_inter_linear_224_imagenet_fp32_v1'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve_specs(cfg):
    specs = []
    for spec in cfg['models']:
        spec = dict(spec)
        path = Path(spec['checkpoint'])
        if not path.is_absolute():
            path = Path(cfg['weights_root']) / path
        print(f"Checking checkpoint: {spec['id']}", flush=True)
        spec['path'] = str(path.resolve(strict=True))
        spec['sha256'] = sha256_file(path)
        specs.append(spec)
    if len(specs) != 4 or len({s['id'] for s in specs}) != 4:
        raise ValueError('This workflow requires exactly four distinct CNN models.')
    return specs


def preprocess_rgb(image, size=224):
    """Match A.Resize + A.Normalize in the original validation transforms."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            rgb = np.asarray(im.convert('RGB'))
    elif isinstance(image, Image.Image):
        rgb = np.asarray(image.convert('RGB'))
    else:
        rgb = np.asarray(image)  # array input explicitly uses RGB
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class TorchCNN:
    def __init__(self, spec, device='cpu'):
        import timm
        if spec.get('input_size', 224) != 224:
            raise ValueError('This verified preprocessing pipeline requires input_size=224.')
        self.spec, self.device = spec, torch.device(device)
        state = torch.load(spec['path'], map_location='cpu', weights_only=True)
        if 'model_state_dict' in state:
            state = state.get('ema_state_dict', state['model_state_dict'])
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        if spec.get('dann_backbone'):
            # DANN classification uses the complete timm backbone (including classifier).
            # The domain-discriminator branch is needed only for adversarial training.
            state = {k.removeprefix('backbone.'): v for k, v in state.items()
                     if k.startswith('backbone.')}
            if not state:
                raise ValueError('DANN checkpoint has no backbone.* parameters.')
        self.net = timm.create_model(spec['backbone'], pretrained=False, num_classes=7)
        self.net.load_state_dict(state, strict=True)
        self.net.requires_grad_(False).eval().to(self.device)

    @torch.inference_mode()
    def predict_tensor(self, x):
        logits = self.net(x.to(self.device, non_blocking=True))
        if logits.ndim != 2 or logits.shape[1] != 7:
            raise ValueError(f"Unexpected output for {self.spec['id']}: {logits.shape}")
        return logits.float().cpu().numpy()

    def close(self):
        self.net.cpu()
        del self.net
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


def make_mlp():
    return nn.Sequential(nn.Linear(28, 32), nn.GELU(), nn.Dropout(0.3), nn.Linear(32, 7))


def meta_probabilities(bundle, X):
    """X is concatenated probabilities in the exact saved model/label order."""
    X = torch.as_tensor(X, dtype=torch.float32, device='cpu')
    if X.ndim != 2 or X.shape[1] != 28:
        raise ValueError(f'Expected [N,28] probabilities, got {tuple(X.shape)}')
    method = bundle['method']
    with torch.inference_mode():
        if method == 'stack_lr':
            p = torch.softmax(X @ bundle['coef'].T + bundle['intercept'], dim=1)
        elif method in ('soft_vote', 'weighted_avg', 'single'):
            p = (X.reshape(-1, 4, 7) * bundle['weights'][None, :, None]).sum(1)
        elif method == 'stack_mlp':
            net = make_mlp()
            net.load_state_dict(bundle['state_dict'], strict=True)
            p = torch.softmax(net.eval()(X), dim=1)
        else:
            raise ValueError(f'Unknown method: {method}')
    return p.numpy()


def load_bundle(path):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('format') != FORMAT or bundle['labels'] != CANONICAL_LABELS:
        raise ValueError('Not a compatible cnn4 fusion bundle.')
    if bundle.get('preprocess_version') != PREPROCESS_VERSION:
        raise ValueError('Preprocessing version mismatch; regenerate fusion artifacts.')
    if bundle['ids'] != [s['id'] for s in bundle['models']]:
        raise ValueError('Saved model ordering is inconsistent.')
    return bundle


class CNN4Predictor:
    """Input: cropped face path/PIL/RGB array. RetinaFace alignment stays upstream."""
    def __init__(self, meta_path, device='cpu'):
        self.bundle = load_bundle(meta_path)
        self.models = []
        for spec in self.bundle['models']:
            if sha256_file(spec['path']) != spec['sha256']:
                raise ValueError(f"Base checkpoint changed: {spec['path']}")
            self.models.append(TorchCNN(spec, device))

    def predict(self, face):
        x = preprocess_rgb(face).unsqueeze(0)
        blocks = []
        for model in self.models:
            z = torch.from_numpy(model.predict_tensor(x))
            blocks.append(torch.softmax(z, 1).numpy())
        return meta_probabilities(self.bundle, np.concatenate(blocks, axis=1))[0]

    def predict_label(self, face):
        p = self.predict(face)
        k = int(p.argmax())
        return CANONICAL_LABELS[k], float(p[k])
