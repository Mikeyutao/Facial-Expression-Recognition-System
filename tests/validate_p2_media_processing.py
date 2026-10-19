"""Local P2 validation with the supplied P1 checkpoint and image assets.

The video created here is synthetic: it repeats a supplied image to validate
OpenCV VideoCapture and P2 frame scheduling. It is not camera footage.
"""

from argparse import Namespace
import json
from pathlib import Path
from time import perf_counter

import cv2

from demo.combined.backend.face_detection import prepare_detector
from demo.combined.backend.pipeline import (
    _open_camera_capture,
    iter_video_frames,
    process_image_input,
)


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "demo" / "test_data"
OUTPUT_DIR = ROOT / "validation_outputs" / "p2_m2"
CHECKPOINT = ROOT / "Pytorch_Retinaface" / "trained_models" / "mobilenet0.25_Final.pth"
IMAGE_NAMES = ("image.png", "multiface.png", "multiface_small.png", "stronng.png")


def make_args():
    return Namespace(
        network="mobile0.25",
        trained_model=str(CHECKPOINT),
        cpu=True,
        confidence_threshold=0.02,
        top_k=5000,
        nms_threshold=0.4,
        keep_top_k=750,
        vis_thres=0.6,
        min_face_side_expression=20,
        frame_interval=2,
        camera_id=0,
    )


def write_synthetic_video(image_bgr, path):
    frame = cv2.resize(image_bgr, (480, 314), interpolation=cv2.INTER_AREA)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (480, 314))
    if not writer.isOpened():
        raise OSError(f"Could not write synthetic validation video: {path}")
    try:
        for _ in range(8):
            writer.write(frame)
    finally:
        writer.release()
    return frame.shape


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = make_args()
    load_started = perf_counter()
    net, cfg, device = prepare_detector(args)
    load_seconds = perf_counter() - load_started

    report = {
        "device": str(device),
        "model_load_seconds": round(load_seconds, 4),
        "images": [],
        "synthetic_video": {},
        "webcam_probe": {},
    }
    image_cache = {}
    for name in IMAGE_NAMES:
        path = IMAGE_DIR / name
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Could not read image as BGR: {path}")
        image_cache[name] = image_bgr
        started = perf_counter()
        result = process_image_input(net, cfg, device, args, image_path=path)
        seconds = perf_counter() - started
        report["images"].append({
            "name": name,
            "shape_hwc": list(image_bgr.shape),
            "detections": int(len(result["detections"])),
            "faces": int(len(result["faces"])),
            "face_errors": result["face_errors"],
            "seconds": round(seconds, 4),
            "frame_is_bgr": bool(result["frame_bgr"].shape[2] == 3),
        })

    synthetic_path = OUTPUT_DIR / "synthetic_multiface.avi"
    source_shape = write_synthetic_video(image_cache["multiface.png"], synthetic_path)
    video_started = perf_counter()
    frames = list(iter_video_frames(net, cfg, device, args, synthetic_path))
    video_seconds = perf_counter() - video_started
    detection_frames = [frame for frame in frames if frame["is_detection_frame"]]
    report["synthetic_video"] = {
        "path": str(synthetic_path.relative_to(ROOT)),
        "source": "8 repeated frames generated from demo/test_data/multiface.png",
        "frame_shape_hwc": list(source_shape),
        "frames_read": len(frames),
        "detection_read_counts": [frame["read_count"] for frame in detection_frames],
        "faces_per_detection_frame": [len(frame["faces"]) for frame in detection_frames],
        "seconds": round(video_seconds, 4),
        "read_fps": round(len(frames) / video_seconds, 3),
        "detection_fps": round(len(detection_frames) / video_seconds, 3),
    }

    try:
        camera = _open_camera_capture(args.camera_id, warmup_reads=1)
        try:
            ok, frame = camera.read()
            report["webcam_probe"] = {
                "status": "available" if ok and frame is not None and frame.size else "opened_but_no_frame",
                "frame_shape_hwc": list(frame.shape) if ok and frame is not None and frame.size else None,
            }
        finally:
            camera.release()
    except OSError as exc:
        report["webcam_probe"] = {"status": "unavailable", "reason": str(exc)}

    results_path = OUTPUT_DIR / "results.json"
    results_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for item in report["images"]:
        print(f"{item['name']}: dets={item['detections']} faces={item['faces']} seconds={item['seconds']}")
    print("video:", report["synthetic_video"])
    print("webcam:", report["webcam_probe"])
    print("results:", results_path)


if __name__ == "__main__":
    main()
