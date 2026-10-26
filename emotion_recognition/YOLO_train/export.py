"""Export a trained YOLO11 classifier to ONNX with the project model interface.

A plain Ultralytics ONNX export expects RGB input scaled to [0, 1] and returns
probabilities in alphabetical folder order. The shared ONNX backend
(``evaluation.predictors.OnnxPredictor``) uses the CNN convention instead:

- input ``input``: float32 RGB ``(N, 3, H, W)``, ImageNet mean/std normalized
- output ``output``: ``(N, 7)`` probabilities in ``labels.CLASS_NAMES`` order

``ProjectInterfaceModel`` wraps the YOLO network so the exported model follows
that convention and can be used anywhere a CNN ONNX model is accepted.

Example:
    python -m emotion_recognition.YOLO_train.export --weights runs/yolo/rafdb/<run>/weights/best.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from emotion_recognition.YOLO_train.labels import NUM_CLASSES, yolo_to_project_index
from emotion_recognition.YOLO_train.train import resolve_path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_NAME = "input"
OUTPUT_NAME = "output"


class ProjectInterfaceModel(nn.Module):
    """Wrap a YOLO classification network with the project input/output convention."""

    def __init__(self, network, yolo_names):
        super().__init__()
        self.network = network
        mapping = yolo_to_project_index(yolo_names)
        # Column j of the output is the YOLO class whose project ID is j.
        self.register_buffer("order", torch.as_tensor(np.argsort(mapping), dtype=torch.long))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        # Undo ImageNet normalization: YOLO expects RGB in [0, 1].
        probs = self.network(x * self.std + self.mean)
        if isinstance(probs, (list, tuple)):
            probs = probs[0]
        return probs.index_select(1, self.order)


def build_export_model(weights):
    """Load a YOLO checkpoint and return the wrapped model in eval mode."""
    from ultralytics import YOLO

    yolo = YOLO(str(resolve_path(weights)))
    if yolo.task != "classify":
        raise ValueError(f"Expected a classification checkpoint, got task {yolo.task!r}")
    network = yolo.model.float().eval()
    for p in network.parameters():
        p.requires_grad_(False)
    return ProjectInterfaceModel(network, yolo.names).eval()


def export_onnx(model, output_path, imgsz=224, opset=18):
    """Export ``model`` to ONNX with a dynamic batch dimension."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    kwargs = dict(
        export_params=True,
        opset_version=opset,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
    )
    with torch.no_grad():
        try:
            dynamic_batch = torch.export.Dim("batch_size")
            torch.onnx.export(
                model,
                (dummy,),
                str(output_path),
                dynamo=True,
                dynamic_shapes=({0: dynamic_batch},),
                **kwargs,
            )
        except (AttributeError, TypeError):
            # PyTorch 2.3 uses the legacy exporter and dynamic_axes API.
            torch.onnx.export(
                model,
                dummy,
                str(output_path),
                do_constant_folding=True,
                dynamic_axes={INPUT_NAME: {0: "batch_size"}, OUTPUT_NAME: {0: "batch_size"}},
                **kwargs,
            )
    return output_path


def preprocess(images, imgsz=224):
    """Prepare BGR images the same way as the shared ONNX backend."""
    batch = []
    for image in images:
        if not isinstance(image, np.ndarray):
            path = str(image)
            # imdecode also handles non-ASCII paths on Windows, unlike cv2.imread.
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if Path(path).is_file() else None
            if image is None:
                raise ValueError(f"Cannot read image: {path}")
        rgb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        normalized = (rgb.astype(np.float32) / 255.0 - np.float32(IMAGENET_MEAN)) / np.float32(IMAGENET_STD)
        batch.append(np.transpose(normalized, (2, 0, 1)))
    return np.stack(batch).astype(np.float32)


def verify_onnx(model, onnx_path, inputs, atol=1e-4):
    """Compare PyTorch and ONNX Runtime outputs and return the maximum difference."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_probs = session.run([OUTPUT_NAME], {INPUT_NAME: inputs})[0]
    with torch.no_grad():
        torch_probs = model(torch.from_numpy(inputs)).numpy()

    if onnx_probs.shape != (len(inputs), NUM_CLASSES):
        raise ValueError(f"Expected ONNX output shape ({len(inputs)}, {NUM_CLASSES}), got {onnx_probs.shape}")
    max_diff = float(np.abs(onnx_probs - torch_probs).max())
    if max_diff > atol:
        raise RuntimeError(f"ONNX output differs from PyTorch by {max_diff:.2e} (tolerance {atol:.0e})")
    return max_diff


def default_output_path(weights):
    weights = resolve_path(weights)
    return weights.with_suffix(".onnx")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Export a YOLO11 expression classifier to ONNX")
    parser.add_argument("--weights", required=True, help="Trained checkpoint (best.pt)")
    parser.add_argument("--output", help="ONNX file; defaults to the checkpoint path with .onnx")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--verify-images", nargs="*", default=[],
                        help="Images used to compare PyTorch and ONNX outputs (random inputs are always checked)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model = build_export_model(args.weights)
    output = resolve_path(args.output) if args.output else default_output_path(args.weights)
    export_onnx(model, output, args.imgsz, args.opset)
    print(f"ONNX model saved to: {output}")

    random_inputs = np.random.default_rng(0).standard_normal((4, 3, args.imgsz, args.imgsz)).astype(np.float32)
    print(f"Max difference (random inputs): {verify_onnx(model, output, random_inputs):.2e}")
    if args.verify_images:
        images = preprocess([resolve_path(p) for p in args.verify_images], args.imgsz)
        print(f"Max difference ({len(images)} images): {verify_onnx(model, output, images):.2e}")
    return output


if __name__ == "__main__":
    main()
