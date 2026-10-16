"""Predict expression probabilities for face images with a trained YOLO11 classifier.

Inputs are image paths or aligned BGR face arrays (the output of
``demo.combined.backend.expression_recognition.align_face``). Probabilities
are returned in the project class order from ``labels.CLASS_NAMES``.

Example:
    python -m emotion_recognition.YOLO_train.infer --weights best.pt --image face.jpg
"""

import argparse

import numpy as np

from emotion_recognition.YOLO_train.labels import CLASS_NAMES, reorder_probs
from emotion_recognition.YOLO_train.train import resolve_path


def load_model(weights):
    from ultralytics import YOLO

    return YOLO(str(resolve_path(weights)))


def predict_probs(model, images, imgsz=224, device=None):
    """Return an ``(N, 7)`` array of probabilities in the project class order.

    ``images`` is one image (path or BGR ``np.ndarray``) or a list of images.
    """
    if isinstance(images, (str, np.ndarray)) or not isinstance(images, (list, tuple)):
        images = [images]
    if len(images) == 0:
        return np.empty((0, len(CLASS_NAMES)), dtype=np.float32)

    results = model.predict(list(images), imgsz=imgsz, device=device, verbose=False)
    probs = np.stack([result.probs.data.cpu().numpy() for result in results])
    return reorder_probs(probs, model.names)


def predict_image(model, image, imgsz=224, device=None):
    """Predict one image and return the top label, its confidence, and all probabilities."""
    probs = predict_probs(model, image, imgsz, device)[0]
    top = int(probs.argmax())
    return {
        "label": CLASS_NAMES[top],
        "confidence": float(probs[top]),
        "probs": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict the expression of a face image")
    parser.add_argument("--weights", required=True, help="Trained checkpoint (best.pt)")
    parser.add_argument("--image", required=True, help="Aligned face image")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--device", help="Device, e.g. 0 or cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = predict_image(load_model(args.weights), args.image, args.imgsz, args.device)
    print(f"Prediction: {result['label']} ({result['confidence']:.4f})")
    for name, p in result["probs"].items():
        print(f"  {name:<8} {p:.4f}")
    return result


if __name__ == "__main__":
    main()
