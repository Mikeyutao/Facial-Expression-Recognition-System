"""Single-image RetinaFace detection for the unified backend."""

from pathlib import Path
import time

import numpy as np
import torch

from Pytorch_Retinaface.data.config import cfg_mnet, cfg_re50
from Pytorch_Retinaface.layers.functions.prior_box import PriorBox
from Pytorch_Retinaface.models.retinaface import RetinaFace
from Pytorch_Retinaface.utils.box_utils import decode, decode_landm
from Pytorch_Retinaface.utils.nms.py_cpu_nms import py_cpu_nms


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[3]
    / "Pytorch_Retinaface"
    / "trained_models"
    / "mobilenet0.25_Final.pth"
)


def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    print("Missing keys:{}".format(len(missing_keys)))
    print("Unused checkpoint keys:{}".format(len(unused_pretrained_keys)))
    print("Used keys:{}".format(len(used_pretrained_keys)))
    if missing_keys or unused_pretrained_keys:
        raise ValueError(
            "RetinaFace checkpoint keys do not match the selected network: "
            f"{len(missing_keys)} missing, {len(unused_pretrained_keys)} unexpected"
        )
    return True


def remove_prefix(state_dict, prefix):
    """Old style model stores parameter names with a leading 'module.'."""
    print("remove prefix '{}'".format(prefix))
    transform_key = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {transform_key(key): value for key, value in state_dict.items()}


def load_model(model, pretrained_path, load_to_cpu=True):
    pretrained_path = Path(pretrained_path)
    if not pretrained_path.is_file():
        raise FileNotFoundError(f"RetinaFace checkpoint not found: {pretrained_path}")
    print("Loading pretrained model from {}".format(pretrained_path))
    device = torch.device("cpu" if load_to_cpu or not torch.cuda.is_available() else "cuda")
    pretrained_dict = torch.load(pretrained_path, map_location=device, weights_only=True)
    if not isinstance(pretrained_dict, dict):
        raise ValueError("RetinaFace checkpoint must contain a state_dict")
    if "state_dict" in pretrained_dict:
        pretrained_dict = pretrained_dict["state_dict"]
    if not isinstance(pretrained_dict, dict):
        raise ValueError("RetinaFace state_dict must be a mapping")
    pretrained_dict = remove_prefix(pretrained_dict, "module.")
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=True)
    model._retinaface_checkpoint_loaded = True
    return model


def prepare_detector(args):
    if args.network == "mobile0.25":
        cfg = cfg_mnet
    elif args.network == "resnet50":
        cfg = cfg_re50
    else:
        raise ValueError(f"Unsupported RetinaFace backbone: {args.network}")

    net = RetinaFace(cfg=cfg, phase="test")
    checkpoint = getattr(args, "trained_model", None) or DEFAULT_CHECKPOINT
    cpu = bool(getattr(args, "cpu", True)) or not torch.cuda.is_available()
    net = load_model(net, checkpoint, cpu)
    net.eval()
    device = torch.device("cpu" if cpu else "cuda")
    net = net.to(device)
    return net, cfg, device


def _validate_bgr_image(img_raw):
    if not isinstance(img_raw, np.ndarray) or img_raw.ndim != 3 or img_raw.shape[2] != 3:
        raise ValueError("img_raw must be a BGR ndarray with shape (H, W, 3)")
    if img_raw.shape[0] == 0 or img_raw.shape[1] == 0:
        raise ValueError("img_raw must not be empty")
    if img_raw.dtype.kind not in "uif" or not np.isfinite(img_raw).all():
        raise ValueError("img_raw must contain finite numeric BGR values")


# PriorBox is generated in pure Python and dominates per-frame detection time,
# while camera and video frames keep the same size; reuse it per frame shape.
_PRIOR_CACHE = {}
_PRIOR_CACHE_SIZE = 16


def _cached_priors(cfg, height, width, device):
    key = (cfg["name"], int(height), int(width), str(device))
    priors = _PRIOR_CACHE.get(key)
    if priors is None:
        priors = PriorBox(cfg, image_size=(height, width)).forward().to(device)
        if len(_PRIOR_CACHE) >= _PRIOR_CACHE_SIZE:
            _PRIOR_CACHE.clear()
        _PRIOR_CACHE[key] = priors
    return priors


def detect_faces(net, cfg, device, img_raw, args, print_timing=False):
    _validate_bgr_image(img_raw)
    if not getattr(net, "_retinaface_checkpoint_loaded", False):
        raise RuntimeError("RetinaFace detector requires a fully loaded checkpoint")

    resize = 1
    img = np.float32(img_raw).copy()
    im_height, im_width, _ = img.shape
    scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).unsqueeze(0)
    img = img.to(device)
    scale = scale.to(device)

    with torch.inference_mode():
        if print_timing:
            tic = time.time()
            loc, conf, landms = net(img)
            print("net forward time: {:.4f} s".format(time.time() - tic))
        else:
            loc, conf, landms = net(img)

        priors = _cached_priors(cfg, im_height, im_width, device)
        prior_data = priors.data
        if loc.shape[1] != len(priors) or conf.shape[1] != len(priors) or landms.shape[1] != len(priors):
            raise ValueError("RetinaFace head count does not match generated priors")

        boxes = decode(loc.data.squeeze(0), prior_data, cfg["variance"])
        boxes = boxes * scale / resize
        boxes = boxes.cpu().numpy()
        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]

        landms = decode_landm(landms.data.squeeze(0), prior_data, cfg["variance"])
        scale1 = torch.Tensor(
            [img.shape[3], img.shape[2], img.shape[3], img.shape[2], img.shape[3],
             img.shape[2], img.shape[3], img.shape[2], img.shape[3], img.shape[2]]
        ).to(device)
        landms = landms * scale1 / resize
        landms = landms.cpu().numpy()

    inds = np.where(scores > args.confidence_threshold)[0]
    boxes = boxes[inds]
    landms = landms[inds]
    scores = scores[inds]

    order = scores.argsort()[::-1][: args.top_k]
    boxes = boxes[order]
    landms = landms[order]
    scores = scores[order]

    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
    keep = py_cpu_nms(dets, args.nms_threshold)
    dets = dets[keep, :][: args.keep_top_k, :]
    landms = landms[keep][: args.keep_top_k, :]
    dets = np.concatenate((dets, landms), axis=1)
    return dets
