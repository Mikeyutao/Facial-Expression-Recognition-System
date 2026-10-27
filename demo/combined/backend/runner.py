"""Unified P2 backend runner for image, video, and webcam inference.

This module intentionally has no Gradio dependency. It combines the M2 media
pipeline with one seven-class expression predictor and returns numeric results
plus optional OpenCV-rendered artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Iterator, Sequence
import uuid

import cv2
import numpy as np

from emotion_recognition.YOLO_train.labels import CLASS_NAMES
from evaluation.core import validate_probabilities
from evaluation.predictors import CnnPredictor, OnnxPredictor, YoloPredictor

from .face_detection import prepare_detector
from .pipeline import iter_video_frames, iter_webcam_frames, process_image_input
from .result_mapping import render_frame_result
from .video_encoding import transcode_browser_mp4


class UnifiedRunner:
    """Connect RetinaFace media processing to one expression classifier."""

    def __init__(
        self,
        detector: Any,
        detector_cfg: dict[str, Any],
        detector_device: Any,
        expression_predictor: Any,
        detector_args: Any,
    ):
        self.detector = detector
        self.detector_cfg = detector_cfg
        self.detector_device = detector_device
        self.expression_predictor = expression_predictor
        self.detector_args = detector_args

    @classmethod
    def from_args(cls, args: Any) -> "UnifiedRunner":
        detector, detector_cfg, detector_device = prepare_detector(args)
        return cls(
            detector,
            detector_cfg,
            detector_device,
            build_expression_predictor(args),
            args,
        )

    def classify_frame(self, frame_result: dict[str, Any]) -> dict[str, Any]:
        """Attach project-order probabilities to every successfully aligned face."""
        result = dict(frame_result)
        faces = [dict(face) for face in frame_result.get("faces", [])]
        result["faces"] = faces
        candidate_indices = [
            index for index, face in enumerate(faces) if face.get("aligned_bgr") is not None
        ]
        if not candidate_indices:
            result["expression_inference_ms"] = 0.0
            return result

        aligned_faces = [faces[index]["aligned_bgr"] for index in candidate_indices]
        started = time.perf_counter()
        probabilities = validate_probabilities(
            self.expression_predictor(aligned_faces), len(aligned_faces)
        )
        result["expression_inference_ms"] = (time.perf_counter() - started) * 1000.0

        for face_index, scores in zip(candidate_indices, probabilities):
            class_id = int(scores.argmax())
            faces[face_index]["expression"] = {
                "class_id": class_id,
                "label": CLASS_NAMES[class_id],
                "confidence": float(scores[class_id]),
                "probabilities": {
                    label: float(score) for label, score in zip(CLASS_NAMES, scores)
                },
            }
        return result

    def annotate(self, frame_result: dict[str, Any]) -> np.ndarray:
        """Render one result through the P3 multi-face visualization adapter."""
        return render_frame_result(
            frame_result,
            vis_thres=float(getattr(self.detector_args, "vis_thres", 0.6)),
        )

    def process_image(
        self,
        *,
        image_path: str | Path | None = None,
        image_numpy: np.ndarray | None = None,
        input_color: str = "bgr",
    ) -> dict[str, Any]:
        raw = process_image_input(
            self.detector,
            self.detector_cfg,
            self.detector_device,
            self.detector_args,
            image_path=image_path,
            image_numpy=image_numpy,
            input_color=input_color,
            include_crops=True,
        )
        return self.classify_frame(raw)

    def iter_video(self, video_path: str | Path, **kwargs: Any) -> Iterator[dict[str, Any]]:
        stream = iter_video_frames(
            self.detector,
            self.detector_cfg,
            self.detector_device,
            self.detector_args,
            video_path,
            include_crops=True,
            **kwargs,
        )
        try:
            for raw in stream:
                yield self.classify_frame(raw) if raw["is_detection_frame"] else raw
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()

    def iter_webcam(self, **kwargs: Any) -> Iterator[dict[str, Any]]:
        stream = iter_webcam_frames(
            self.detector,
            self.detector_cfg,
            self.detector_device,
            self.detector_args,
            include_crops=True,
            **kwargs,
        )
        try:
            for raw in stream:
                yield self.classify_frame(raw) if raw["is_detection_frame"] else raw
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()

    def run_image(self, image_path: str | Path, output_path: str | Path) -> dict[str, Any]:
        result = self.process_image(image_path=image_path)
        output = _prepare_output_path(output_path)
        if not cv2.imwrite(str(output), self.annotate(result)):
            raise OSError(f"Could not write output image: {output}")
        summary = frame_summary(result)
        summary["output_path"] = str(output)
        _write_json(output.with_suffix(output.suffix + ".json"), summary)
        return summary

    def run_video(self, video_path: str | Path, output_path: str | Path) -> dict[str, Any]:
        output = _prepare_output_path(output_path)
        browser_mp4 = output.suffix.lower() == ".mp4"
        staging_video = (
            output.with_name(f".{output.stem}.opencv-{uuid.uuid4().hex}.mp4")
            if browser_mp4
            else output
        )
        writer = None
        jsonl_path = output.with_suffix(output.suffix + ".jsonl")
        staging_jsonl = jsonl_path.with_name(
            f".{jsonl_path.name}.tmp-{uuid.uuid4().hex}"
        )
        frames = detection_frames = face_count = 0
        started = time.perf_counter()
        stream = self.iter_video(video_path)
        try:
            try:
                with staging_jsonl.open("w", encoding="utf-8") as jsonl:
                    for result in stream:
                        annotated = self.annotate(result)
                        if writer is None:
                            fps = float(result.get("media_fps") or 25.0)
                            writer = _open_video_writer(
                                staging_video, annotated.shape[1], annotated.shape[0], fps
                            )
                        writer.write(annotated)
                        frames += 1
                        detection_frames += int(bool(result["is_detection_frame"]))
                        face_count += len(result.get("faces", []))
                        jsonl.write(json.dumps(frame_summary(result), ensure_ascii=False) + "\n")
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
                if writer is not None:
                    writer.release()
            if frames == 0:
                raise ValueError(f"Video produced no readable frames: {video_path}")
            if browser_mp4:
                transcode_browser_mp4(
                    staging_video,
                    output,
                    original_video=video_path,
                )
            staging_jsonl.replace(jsonl_path)
        finally:
            staging_jsonl.unlink(missing_ok=True)
            if browser_mp4:
                staging_video.unlink(missing_ok=True)
        return {
            "mode": "video",
            "input_path": str(Path(video_path).expanduser().resolve()),
            "output_path": str(output),
            "results_path": str(jsonl_path),
            "frames": frames,
            "detection_frames": detection_frames,
            "faces": face_count,
            "video_codec": "h264" if browser_mp4 else "mjpeg",
            "elapsed_seconds": time.perf_counter() - started,
        }

    def run_webcam(
        self,
        *,
        output_path: str | Path | None = None,
        display: bool = True,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        output = _prepare_output_path(output_path) if output_path else None
        writer = None
        frames = detection_frames = face_count = 0
        started = time.perf_counter()
        stream = self.iter_webcam(**kwargs)
        try:
            for result in stream:
                annotated = self.annotate(result)
                if output is not None and writer is None:
                    writer = _open_video_writer(output, annotated.shape[1], annotated.shape[0], 25.0)
                if writer is not None:
                    writer.write(annotated)
                frames += 1
                detection_frames += int(bool(result["is_detection_frame"]))
                face_count += len(result.get("faces", []))
                if display:
                    cv2.imshow("Facial Expression Recognition", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()
        return {
            "mode": "webcam",
            "output_path": str(output) if output else None,
            "frames": frames,
            "detection_frames": detection_frames,
            "faces": face_count,
            "elapsed_seconds": time.perf_counter() - started,
        }


def build_expression_predictor(args: Any) -> Any:
    backend = args.expression_backend
    if backend == "yolo":
        return YoloPredictor(args.expression_weights, args.image_size, args.expression_device)
    if backend == "cnn":
        if not args.architecture:
            raise ValueError("--architecture is required for the CNN backend")
        return CnnPredictor(
            args.expression_weights,
            args.architecture,
            args.image_size,
            args.expression_device,
            args.drop_rate,
        )
    if backend == "onnx":
        return OnnxPredictor(args.expression_weights, args.image_size, args.expression_device)
    raise ValueError(f"Unsupported expression backend: {backend}")


def frame_summary(result: dict[str, Any]) -> dict[str, Any]:
    faces = []
    for face in result.get("faces", []):
        item = {
            "detection_index": int(face["detection_index"]),
            "bbox": [float(value) for value in face["bbox"]],
            "score": float(face["score"]),
            "expression": face.get("expression"),
        }
        faces.append(item)
    return {
        "source": result.get("source"),
        "frame_index": result.get("frame_index"),
        "read_count": result.get("read_count"),
        "timestamp_ms": result.get("timestamp_ms"),
        "is_detection_frame": bool(result.get("is_detection_frame")),
        "expression_inference_ms": result.get("expression_inference_ms"),
        "faces": faces,
        "face_errors": result.get("face_errors", []),
    }


def _prepare_output_path(output_path: str | Path) -> Path:
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _open_video_writer(output: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
    codec = "MJPG" if output.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not create output video: {output}")
    return writer


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified facial-expression backend runner")
    parser.add_argument("--mode", required=True, choices=("image", "video", "webcam"))
    parser.add_argument("--input", help="Image or video path; not used for webcam")
    parser.add_argument("--output", help="Annotated image/video output path")

    parser.add_argument("--detector-weights", dest="trained_model", required=True)
    parser.add_argument("--network", default="mobile0.25", choices=("mobile0.25", "resnet50"))
    parser.add_argument("--cpu", action="store_true", help="Force RetinaFace onto CPU")
    parser.add_argument("--confidence-threshold", type=float, default=0.02)
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    parser.add_argument("--keep-top-k", type=int, default=750)
    parser.add_argument("--vis-thres", type=float, default=0.6)
    parser.add_argument("--min-face-side-expression", type=int, default=20)

    parser.add_argument("--expression-backend", required=True, choices=("yolo", "cnn", "onnx"))
    parser.add_argument("--expression-weights", required=True)
    parser.add_argument("--expression-device", default="auto")
    parser.add_argument("--architecture", help="Required by the CNN backend")
    parser.add_argument("--drop-rate", type=float, default=0.0)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--frame-interval", type=int, default=2)
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--no-display", action="store_true", help="Do not open an OpenCV webcam window")
    return parser


def _default_output(mode: str) -> Path | None:
    if mode == "image":
        return Path("runs/inference/image-result.jpg")
    if mode == "video":
        return Path("runs/inference/video-result.mp4")
    return None


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.mode in ("image", "video") and not args.input:
        raise ValueError(f"--input is required for {args.mode} mode")
    runner = UnifiedRunner.from_args(args)
    output = Path(args.output) if args.output else _default_output(args.mode)
    if args.mode == "image":
        summary = runner.run_image(args.input, output)
    elif args.mode == "video":
        summary = runner.run_video(args.input, output)
    else:
        summary = runner.run_webcam(
            output_path=output,
            display=not args.no_display,
            max_frames=args.max_frames,
            camera_id=args.camera_id,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
