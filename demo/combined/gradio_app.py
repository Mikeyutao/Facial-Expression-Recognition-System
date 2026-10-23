"""Gradio interface for the unified P3 facial-expression pipeline.

The UI is deliberately a thin adapter: model loading and inference remain in
``backend.runner``, while this module handles RGB/BGR conversion, temporary
video outputs and Gradio events.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any, Sequence
import uuid

import cv2
import numpy as np

from demo.combined.backend.runner import UnifiedRunner, frame_summary


@dataclass(frozen=True)
class AppInfo:
    detector: str
    expression_backend: str
    expression_model: str
    class_order: tuple[str, ...] = (
        "Neutral",
        "Happy",
        "Sad",
        "Surprise",
        "Fear",
        "Disgust",
        "Anger",
    )


def _media_path(value: Any) -> str:
    if isinstance(value, (str, Path)):
        path = Path(value)
    elif isinstance(value, dict):
        path = Path(value.get("path") or value.get("name") or "")
    else:
        path = Path(getattr(value, "path", ""))
    if not path.is_file():
        raise ValueError("Please provide a readable video file")
    return str(path.resolve())


class GradioController:
    """Thread-safe callbacks shared by the browser UI and end-to-end tests."""

    def __init__(
        self,
        runner: UnifiedRunner,
        *,
        output_dir: str | Path = "runs/gradio",
        vis_thres: float = 0.6,
    ):
        self.runner = runner
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.vis_thres = float(vis_thres)
        self._lock = threading.Lock()

    def process_image(self, image_rgb: np.ndarray | None) -> tuple[np.ndarray, dict[str, Any]]:
        if image_rgb is None:
            raise ValueError("Please upload an image")
        with self._lock:
            result = self.runner.process_image(image_numpy=image_rgb, input_color="rgb")
        if hasattr(self.runner, "annotate"):
            annotated_bgr = self.runner.annotate(result)
        else:
            from demo.combined.backend.result_mapping import render_frame_result

            annotated_bgr = render_frame_result(result, vis_thres=self.vis_thres)
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), frame_summary(result)

    def process_webcam_frame(
        self, frame_rgb: np.ndarray | None
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        if frame_rgb is None:
            return None, {"status": "waiting for camera frame"}
        return self.process_image(frame_rgb)

    def process_video(self, video: Any) -> tuple[str, dict[str, Any]]:
        source = _media_path(video)
        output = self.output_dir / f"video-{uuid.uuid4().hex}.mp4"
        with self._lock:
            summary = self.runner.run_video(source, output)
        return str(output), summary


def create_app(controller: GradioController, info: AppInfo):
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Install project requirements to run the Gradio demo") from exc

    with gr.Blocks(title="Facial Expression Recognition", analytics_enabled=False) as app:
        gr.Markdown(
            "# Facial Expression Recognition\n"
            "RetinaFace detection, five-point alignment and seven-class expression recognition. "
            "Predictions describe visible facial appearance, not a person's internal emotional state."
        )
        gr.Markdown(
            f"**Detector:** `{Path(info.detector).name}`  ·  "
            f"**Expression backend:** `{info.expression_backend}`  ·  "
            f"**Model:** `{Path(info.expression_model).name}`  ·  "
            f"**Classes:** `{', '.join(info.class_order)}`"
        )
        with gr.Tabs():
            with gr.Tab("Image"):
                with gr.Row():
                    image_input = gr.Image(type="numpy", sources=["upload", "clipboard"], label="Input image")
                    image_output = gr.Image(type="numpy", label="Annotated result", interactive=False)
                image_json = gr.JSON(label="Detections and probabilities")
                image_button = gr.Button("Run image inference", variant="primary")
                image_button.click(
                    controller.process_image,
                    inputs=image_input,
                    outputs=[image_output, image_json],
                )

            with gr.Tab("Video"):
                video_input = gr.Video(label="Input video")
                video_button = gr.Button("Run video inference", variant="primary")
                video_output = gr.Video(label="Annotated video", interactive=False)
                video_json = gr.JSON(label="Run summary")
                video_button.click(
                    controller.process_video,
                    inputs=video_input,
                    outputs=[video_output, video_json],
                )

            with gr.Tab("Webcam"):
                gr.Markdown("Allow camera access, then start streaming. Each received frame is processed independently.")
                with gr.Row():
                    webcam_input = gr.Image(
                        type="numpy",
                        sources=["webcam"],
                        streaming=True,
                        label="Camera",
                    )
                    webcam_output = gr.Image(type="numpy", streaming=True, label="Live result", interactive=False)
                webcam_json = gr.JSON(label="Latest frame result")
                webcam_input.stream(
                    controller.process_webcam_frame,
                    inputs=webcam_input,
                    outputs=[webcam_output, webcam_json],
                    time_limit=120,
                    stream_every=0.2,
                )
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the complete Gradio FER demo")
    parser.add_argument("--detector-weights", dest="trained_model", required=True)
    parser.add_argument("--network", default="mobile0.25", choices=("mobile0.25", "resnet50"))
    parser.add_argument("--cpu", action="store_true", help="Force RetinaFace onto CPU")
    parser.add_argument("--confidence-threshold", type=float, default=0.02)
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    parser.add_argument("--keep-top-k", type=int, default=750)
    parser.add_argument("--vis-thres", type=float, default=0.6)
    parser.add_argument("--min-face-side-expression", type=int, default=20)
    parser.add_argument("--frame-interval", type=int, default=2)
    parser.add_argument("--camera-id", type=int, default=0)

    parser.add_argument("--expression-backend", required=True, choices=("yolo", "cnn", "onnx"))
    parser.add_argument("--expression-weights", required=True)
    parser.add_argument("--expression-device", default="auto")
    parser.add_argument("--architecture", help="Required for the CNN backend")
    parser.add_argument("--drop-rate", type=float, default=0.0)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--output-dir", default="runs/gradio")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None):
    args = build_parser().parse_args(argv)
    runner = UnifiedRunner.from_args(args)
    controller = GradioController(runner, output_dir=args.output_dir, vis_thres=args.vis_thres)
    info = AppInfo(
        detector=str(Path(args.trained_model).expanduser().resolve()),
        expression_backend=args.expression_backend,
        expression_model=str(Path(args.expression_weights).expanduser().resolve()),
    )
    app = create_app(controller, info)
    print(json.dumps({"server": f"http://{args.server_name}:{args.server_port}", **info.__dict__}, default=list))
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )
    return app


if __name__ == "__main__":
    main()
