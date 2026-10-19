"""P2 media input processing built on the existing RetinaFace P1 API.

The functions in this module return raw BGR frames and numeric face results.
Classification, overlays, video encoding, and UI updates belong to later stages.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from Pytorch_Retinaface.detect import crop_faces

from .expression_recognition import align_face
from .face_detection import detect_faces


FrameResult = dict[str, Any]


def _validate_frame_interval(frame_interval: Any) -> int:
    if isinstance(frame_interval, bool) or not isinstance(frame_interval, int) or frame_interval <= 0:
        raise ValueError("frame_interval must be a positive integer")
    return frame_interval


def _validate_bgr_frame(frame_bgr: Any) -> np.ndarray:
    if not isinstance(frame_bgr, np.ndarray):
        raise ValueError("frame_bgr must be a uint8 BGR ndarray with shape (H, W, 3)")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        raise ValueError("frame_bgr must have nonzero shape (H, W, 3)")
    if frame_bgr.dtype != np.uint8:
        raise ValueError("frame_bgr must have dtype uint8")
    return frame_bgr


def _valid_media_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number >= 0 else None


def _capture_metadata(capture: cv2.VideoCapture) -> dict[str, float | int | None]:
    fps = _valid_media_number(capture.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = None
    width = _valid_media_number(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = _valid_media_number(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = _valid_media_number(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    return {
        "fps": fps,
        "width": int(width) if width and width > 0 else None,
        "height": int(height) if height and height > 0 else None,
        "total_frames": int(total_frames) if total_frames and total_frames > 0 else None,
    }


def _timestamp_ms(capture: cv2.VideoCapture) -> float | None:
    return _valid_media_number(capture.get(cv2.CAP_PROP_POS_MSEC))


def _stop_requested(stop_flag: Any) -> bool:
    if callable(stop_flag):
        return bool(stop_flag())
    if isinstance(stop_flag, list):
        return bool(stop_flag and stop_flag[0])
    return bool(stop_flag)


def _face_thresholds(args: Any) -> tuple[float, int]:
    vis_thres = float(getattr(args, "vis_thres", 0.6))
    min_face_side = int(getattr(args, "min_face_side_expression", 20) or 0)
    return vis_thres, min_face_side


def _validate_detections(detections: Any) -> np.ndarray:
    dets = np.asarray(detections)
    if dets.ndim != 2 or dets.shape[1:] != (15,) or dets.dtype != np.float32:
        raise ValueError("detect_faces must return a float32 array with shape (N, 15)")
    if not np.isfinite(dets).all():
        raise ValueError("detect_faces returned non-finite values")
    return dets


def _extract_faces(frame_bgr: np.ndarray, detections: np.ndarray, args: Any, include_crops: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    vis_thres, min_face_side = _face_thresholds(args)
    faces: list[dict[str, Any]] = []
    face_errors: list[dict[str, Any]] = []
    for detection_index, detection in enumerate(detections):
        score = float(detection[4])
        width = float(detection[2] - detection[0])
        height = float(detection[3] - detection[1])
        if score < vis_thres or (min_face_side > 0 and min(width, height) < min_face_side):
            continue

        face: dict[str, Any] = {
            "detection_index": detection_index,
            "bbox": detection[:4].copy(),
            "score": score,
            "landmarks": detection[5:].copy(),
            "cropped_bgr": None,
            "aligned_bgr": None,
        }
        if include_crops:
            try:
                face["cropped_bgr"] = crop_faces(frame_bgr, detection[None, :], vis_thres)[0]
            except (ValueError, IndexError) as exc:
                face_errors.append({"detection_index": detection_index, "stage": "crop", "error": str(exc)})
        try:
            face["aligned_bgr"] = align_face(frame_bgr, detection[5:])
        except ValueError as exc:
            face_errors.append({"detection_index": detection_index, "stage": "align", "error": str(exc)})
        faces.append(face)
    return faces, face_errors


def process_frame_bgr(net: Any, cfg: dict[str, Any], device: Any, args: Any, frame_bgr: np.ndarray, *, source: str, frame_index: int | None = None, read_count: int | None = None, timestamp_ms: float | None = None, include_crops: bool = True) -> FrameResult:
    """Process one uint8 BGR frame with P1 detection, crop, and full-image alignment."""
    frame = _validate_bgr_frame(frame_bgr).copy()
    detections = _validate_detections(detect_faces(net, cfg, device, frame, args, print_timing=False))
    faces, face_errors = _extract_faces(frame, detections, args, include_crops)
    return {
        "source": source,
        "frame_index": frame_index,
        "read_count": read_count,
        "timestamp_ms": timestamp_ms,
        "is_detection_frame": True,
        "frame_bgr": frame,
        "detections": detections,
        "faces": faces,
        "face_errors": face_errors,
    }


def process_image_input(net: Any, cfg: dict[str, Any], device: Any, args: Any, *, image_path: str | os.PathLike[str] | None = None, image_numpy: np.ndarray | None = None, input_color: str = "bgr", include_crops: bool = True) -> FrameResult:
    """Process an image path or array; arrays take precedence over paths.

    ``input_color`` applies only to ``image_numpy`` and must be explicit:
    ``"bgr"`` for OpenCV arrays or ``"rgb"`` for Gradio-style arrays.
    """
    if input_color not in {"bgr", "rgb"}:
        raise ValueError("input_color must be 'bgr' or 'rgb'")
    if image_numpy is not None:
        frame = _validate_bgr_frame(image_numpy)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if input_color == "rgb" else frame.copy()
    elif image_path is not None:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Could not load image: {path}")
        frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError(f"Could not decode image: {path}")
    else:
        raise ValueError("Either image_path or image_numpy must be provided")
    return process_frame_bgr(net, cfg, device, args, frame_bgr, source="image", include_crops=include_crops)


def _skipped_frame_result(source: str, frame_bgr: np.ndarray, frame_index: int, read_count: int, timestamp_ms: float | None, metadata: dict[str, float | int | None]) -> FrameResult:
    return {
        "source": source,
        "frame_index": frame_index,
        "read_count": read_count,
        "timestamp_ms": timestamp_ms,
        "is_detection_frame": False,
        "frame_bgr": _validate_bgr_frame(frame_bgr).copy(),
        "detections": None,
        "faces": [],
        "face_errors": [],
        "media_fps": metadata["fps"],
        "media_total_frames": metadata["total_frames"],
    }


def iter_video_frames(net: Any, cfg: dict[str, Any], device: Any, args: Any, video_path: str | os.PathLike[str], *, frame_interval: int | None = None, include_crops: bool = True, progress_callback: Callable[[int, int | None], None] | None = None, stop_callback: Callable[[], bool] | None = None, capture_factory: Callable[[str], cv2.VideoCapture] | None = None) -> Iterator[FrameResult]:
    """Stream BGR video frames and detect on successful-read-count intervals.

    A read count starts at one, so the default interval of two first detects on
    the second successfully decoded frame. Skipped frames have ``detections``
    set to ``None`` rather than an empty detection array.
    """
    interval = _validate_frame_interval(getattr(args, "frame_interval", 2) if frame_interval is None else frame_interval)
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not open video: {path}")
    factory = capture_factory or cv2.VideoCapture
    capture = factory(str(path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {path}")
    metadata = _capture_metadata(capture)
    read_count = 0
    try:
        while not _stop_requested(stop_callback):
            ok, frame = capture.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                break
            _validate_bgr_frame(frame)
            read_count += 1
            if progress_callback is not None:
                progress_callback(read_count, metadata["total_frames"])
            timestamp = _timestamp_ms(capture)
            if read_count % interval:
                yield _skipped_frame_result("video", frame, read_count - 1, read_count, timestamp, metadata)
                continue
            result = process_frame_bgr(
                net, cfg, device, args, frame, source="video", frame_index=read_count - 1,
                read_count=read_count, timestamp_ms=timestamp, include_crops=include_crops,
            )
            result["media_fps"] = metadata["fps"]
            result["media_total_frames"] = metadata["total_frames"]
            yield result
    finally:
        capture.release()


def _configure_capture(capture: cv2.VideoCapture) -> None:
    try:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass


def _open_camera_capture(camera_id: int, warmup_reads: int = 5, capture_factory: Callable[[int, int], cv2.VideoCapture] | None = None) -> cv2.VideoCapture:
    """Open a usable local camera using the combined Demo's backend and ID fallbacks."""
    if isinstance(camera_id, bool) or not isinstance(camera_id, int):
        raise ValueError("camera_id must be an integer")
    _validate_frame_interval(warmup_reads)
    candidate_ids = [camera_id] + [value for value in (0, 1, 2) if value != camera_id]
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    factory = capture_factory or cv2.VideoCapture
    last_error: str | None = None
    for candidate_id in candidate_ids:
        for backend in backends:
            capture = factory(candidate_id, backend)
            if not capture.isOpened():
                capture.release()
                last_error = f"Camera did not open: id={candidate_id}, backend={backend}"
                continue
            _configure_capture(capture)
            for _ in range(warmup_reads):
                ok, frame = capture.read()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    return capture
                time.sleep(0.03)
            last_error = f"Camera opened but produced no frames: id={candidate_id}, backend={backend}"
            capture.release()
    raise OSError(f"Could not open camera with readable frames. last_error={last_error}")


def iter_webcam_frames(net: Any, cfg: dict[str, Any], device: Any, args: Any, *, camera_id: int | None = None, frame_interval: int | None = None, include_crops: bool = True, stop_flag: Any = None, warmup_reads: int = 5, max_consecutive_failures: int = 10, max_reconnects: int = 3, failure_sleep_seconds: float = 0.03, open_capture: Callable[[int, int], cv2.VideoCapture] | None = None) -> Iterator[FrameResult]:
    """Stream local-camera BGR frames with bounded reconnects and reliable cleanup."""
    interval = _validate_frame_interval(getattr(args, "frame_interval", 2) if frame_interval is None else frame_interval)
    _validate_frame_interval(max_consecutive_failures)
    if isinstance(max_reconnects, bool) or not isinstance(max_reconnects, int) or max_reconnects < 0:
        raise ValueError("max_reconnects must be a non-negative integer")
    if failure_sleep_seconds < 0:
        raise ValueError("failure_sleep_seconds must be non-negative")
    selected_camera = getattr(args, "camera_id", 0) if camera_id is None else camera_id
    opener = open_capture or (lambda identifier, warmup: _open_camera_capture(identifier, warmup))
    capture = opener(selected_camera, warmup_reads)
    read_count = 0
    failures = 0
    reconnects = 0
    try:
        while not _stop_requested(stop_flag):
            ok, frame = capture.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                failures += 1
                if failures >= max_consecutive_failures:
                    capture.release()
                    if reconnects >= max_reconnects:
                        raise OSError("Camera exceeded its reconnect limit")
                    reconnects += 1
                    capture = opener(selected_camera, warmup_reads)
                    failures = 0
                if failure_sleep_seconds:
                    time.sleep(failure_sleep_seconds)
                continue
            _validate_bgr_frame(frame)
            failures = 0
            read_count += 1
            if read_count % interval:
                yield _skipped_frame_result("webcam", frame, read_count - 1, read_count, None, {"fps": None, "total_frames": None})
                continue
            yield process_frame_bgr(
                net, cfg, device, args, frame, source="webcam", frame_index=read_count - 1,
                read_count=read_count, include_crops=include_crops,
            )
    finally:
        capture.release()
