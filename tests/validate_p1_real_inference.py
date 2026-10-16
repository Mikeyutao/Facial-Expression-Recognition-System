"""Reproducible CPU validation using the supplied RetinaFace checkpoint and images.

Run from the repository root with the project virtual environment.
This script writes validation artifacts; it does not change detector behavior.
"""

from argparse import Namespace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from Pytorch_Retinaface.detect import crop_faces
from demo.combined.backend.expression_recognition import align_face, is_alignment_candidate
from demo.combined.backend.face_detection import detect_faces, prepare_detector


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "Pytorch_Retinaface" / "trained_models" / "mobilenet0.25_Final.pth"
IMAGE_DIR = ROOT / "demo" / "test_data"
OUTPUT_DIR = ROOT / "validation_outputs" / "p1_m2"
IMAGE_NAMES = ("image.png", "multiface.png", "multiface_small.png", "stronng.png")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"OpenCV failed to write {path}")


def main():
    args = Namespace(
        network="mobile0.25",
        trained_model=str(CHECKPOINT),
        cpu=True,
        confidence_threshold=0.02,
        top_k=5000,
        nms_threshold=0.4,
        keep_top_k=750,
        vis_thres=0.6,
        min_face_side_expression=20,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    load_start = perf_counter()
    net, cfg, device = prepare_detector(args)
    load_seconds = perf_counter() - load_start
    if device.type != "cpu" or not net._retinaface_checkpoint_loaded or net.training:
        raise AssertionError("Detector is not a loaded CPU eval model")

    report = {
        "checkpoint": {
            "path": str(CHECKPOINT),
            "sha256": sha256(CHECKPOINT),
            "bytes": CHECKPOINT.stat().st_size,
            "load_seconds": round(load_seconds, 4),
        },
        "device": str(device),
        "thresholds": {
            "confidence_threshold": args.confidence_threshold,
            "top_k": args.top_k,
            "nms_threshold": args.nms_threshold,
            "keep_top_k": args.keep_top_k,
            "vis_thres": args.vis_thres,
            "min_face_side_expression": args.min_face_side_expression,
        },
        "images": [],
        "input_errors": {},
    }

    for name in IMAGE_NAMES:
        path = IMAGE_DIR / name
        img_raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_raw is None or img_raw.ndim != 3 or img_raw.shape[2] != 3:
            raise ValueError(f"Image is not readable as BGR: {path}")
        start = perf_counter()
        dets = detect_faces(net, cfg, device, img_raw, args)
        seconds = perf_counter() - start
        if dets.dtype != np.float32 or dets.ndim != 2 or dets.shape[1] != 15:
            raise AssertionError(f"Bad detection shape or dtype for {name}: {dets.shape} {dets.dtype}")
        if not np.isfinite(dets).all() or ((dets[:, 4] < 0) | (dets[:, 4] > 1)).any():
            raise AssertionError(f"Non-finite detections or invalid confidence for {name}")

        marked = img_raw.copy()
        image_result = {
            "name": name,
            "sha256": sha256(path),
            "shape_hwc": list(img_raw.shape),
            "dtype": str(img_raw.dtype),
            "detect_seconds": round(seconds, 4),
            "detection_count": len(dets),
            "above_vis_threshold": 0,
            "cropped_count": 0,
            "aligned_count": 0,
            "detections": dets.tolist(),
            "issues": [],
        }

        for index, det in enumerate(dets):
            score = float(det[4])
            if score < args.vis_thres:
                continue
            image_result["above_vis_threshold"] += 1
            box = det[:4]
            landmarks = det[5:].reshape(5, 2)
            p1 = (int(box[0]), int(box[1]))
            p2 = (int(box[2]), int(box[3]))
            cv2.rectangle(marked, p1, p2, (0, 255, 0), 2)
            cv2.putText(marked, f"{index}:{score:.3f}", p1, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
            for point_index, (x, y) in enumerate(landmarks):
                cv2.circle(marked, (int(x), int(y)), 3, (0, 0, 255), -1)
                cv2.putText(marked, str(point_index), (int(x) + 3, int(y) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1, cv2.LINE_AA)

            try:
                crop = crop_faces(img_raw, det[None, :], args.vis_thres)[0]
                crop_path = OUTPUT_DIR / f"{path.stem}_face_{index:03d}_crop.png"
                save_image(crop_path, crop)
                image_result["cropped_count"] += 1
            except (ValueError, IndexError) as exc:
                image_result["issues"].append(f"crop {index}: {exc}")

            if is_alignment_candidate(det, args.vis_thres, args.min_face_side_expression):
                try:
                    aligned = align_face(img_raw, det[5:])
                    if aligned.shape != (224, 224, 3) or aligned.dtype != np.uint8:
                        raise AssertionError(f"Bad alignment output: {aligned.shape} {aligned.dtype}")
                    aligned_path = OUTPUT_DIR / f"{path.stem}_face_{index:03d}_aligned.png"
                    save_image(aligned_path, aligned)
                    image_result["aligned_count"] += 1
                except ValueError as exc:
                    image_result["issues"].append(f"align {index}: {exc}")

        overlay_path = OUTPUT_DIR / f"{path.stem}_detections.png"
        save_image(overlay_path, marked)
        image_result["overlay"] = str(overlay_path.relative_to(ROOT))
        report["images"].append(image_result)
        print(
            f"{name}: shape={img_raw.shape} detections={len(dets)} "
            f"score>=0.6={image_result['above_vis_threshold']} "
            f"crops={image_result['cropped_count']} aligned={image_result['aligned_count']} "
            f"seconds={seconds:.4f} issues={image_result['issues']}"
        )

    sample = cv2.imread(str(IMAGE_DIR / IMAGE_NAMES[0]), cv2.IMREAD_COLOR)
    # Real face-free background pixels from image.png; no synthesized detector output.
    face_free_region = sample[:120, 150:280]
    face_free_dets = detect_faces(net, cfg, device, face_free_region, args)
    if face_free_dets.shape != (0, 15) or crop_faces(face_free_region, face_free_dets):
        raise AssertionError(f"Face-free region did not return an empty result: {face_free_dets.shape}")
    face_free_path = OUTPUT_DIR / "image_face_free_region.png"
    save_image(face_free_path, face_free_region)
    report["face_free_region"] = {
        "source": "image.png rows 0:120, columns 150:280 (BGR)",
        "shape_hwc": list(face_free_region.shape),
        "detection_shape": list(face_free_dets.shape),
        "cropped_count": 0,
        "path": str(face_free_path.relative_to(ROOT)),
    }

    for label, invalid in (
        ("none", None),
        ("empty", np.empty((0, 10, 3), dtype=np.uint8)),
        ("grayscale", cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)),
        ("rgba_shape", cv2.cvtColor(sample, cv2.COLOR_BGR2BGRA)),
    ):
        try:
            detect_faces(net, cfg, device, invalid, args)
        except ValueError as exc:
            report["input_errors"][label] = str(exc)
        else:
            raise AssertionError(f"Invalid input was accepted: {label}")

    no_face_args = Namespace(**vars(args))
    no_face_args.confidence_threshold = 1.0
    no_dets = detect_faces(net, cfg, device, sample, no_face_args)
    report["empty_detection_check"] = {
        "method": "real image with confidence_threshold=1.0; tests empty-result branch, not a natural no-face image",
        "shape": list(no_dets.shape),
        "dtype": str(no_dets.dtype),
    }
    if no_dets.shape != (0, 15):
        raise AssertionError(f"Empty detection branch failed: {no_dets.shape}")

    manifest_path = OUTPUT_DIR / "results.json"
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"results: {manifest_path}")


if __name__ == "__main__":
    main()
