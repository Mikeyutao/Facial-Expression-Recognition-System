"""Gradio interface for the unified P3 facial-expression pipeline.

The UI is deliberately a thin adapter: model loading and inference remain in
``backend.runner``, while this module handles RGB/BGR conversion, temporary
video outputs and Gradio events.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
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


APP_CSS = """
.fer-band {padding: 20px 24px; border-radius: 14px; color: #f8fafc;
  background: linear-gradient(110deg, #0f3d3e 0%, #115e59 55%, #0e7490 100%);}
.fer-band h1 {margin: 0 0 4px; font-size: 1.6rem; color: #fff !important;}
.fer-band p {margin: 0; color: #d5f0ec !important;}
.fer-side {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 14px 16px;
  background: var(--block-background-fill);}
.fer-side h3 {margin: 0 0 10px; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;
  color: var(--body-text-color-subdued);}
.fer-kv + h3 {margin-top: 14px;}
.fer-kv {display: grid; grid-template-columns: auto 1fr; gap: 6px 12px; font-size: .88rem;}
.fer-kv .k {color: var(--body-text-color-subdued);}
.fer-kv .v {font-family: var(--font-mono); word-break: break-all;}
.fer-chips {display: flex; flex-wrap: wrap; gap: 6px;}
.fer-chip {font-size: .78rem; padding: 2px 9px; border-radius: 999px;
  background: var(--primary-50); color: var(--primary-700); border: 1px solid var(--primary-200);}
.dark .fer-chip {background: var(--primary-900); color: var(--primary-100); border-color: var(--primary-700);}
.fer-note {font-size: .8rem; color: var(--body-text-color-subdued); line-height: 1.45;}
.fer-hint {color: var(--body-text-color-subdued); font-size: .92rem;}
.fer-faces {display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px;}
.fer-face {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 14px;
  background: var(--block-background-fill);}
.fer-face .head {display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
  margin-bottom: 8px;}
.fer-face .tag {font-weight: 600; color: var(--primary-600);}
.fer-face .meta {font-size: .78rem; color: var(--body-text-color-subdued); white-space: nowrap;}
.fer-face.missing .tag {color: var(--body-text-color-subdued);}
.fer-bar {display: grid; grid-template-columns: 70px 1fr 48px; align-items: center; gap: 8px;
  font-size: .8rem; margin: 3px 0;}
.fer-bar .track {height: 8px; border-radius: 4px; background: var(--neutral-100); overflow: hidden;}
.dark .fer-bar .track {background: var(--neutral-700);}
.fer-bar .fill {height: 100%; background: var(--neutral-400); border-radius: 4px;}
.fer-bar.top .fill {background: var(--primary-500);}
.fer-bar.top span {font-weight: 600;}
.fer-bar .pct {text-align: right; font-variant-numeric: tabular-nums;}
.fer-empty {color: var(--body-text-color-subdued); font-size: .9rem; padding: 8px 2px;}
.fer-stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px;}
.fer-stat {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 10px 14px;
  background: var(--block-background-fill);}
.fer-stat .k {font-size: .75rem; text-transform: uppercase; letter-spacing: .05em;
  color: var(--body-text-color-subdued);}
.fer-stat .v {font-size: 1.25rem; font-weight: 600; font-variant-numeric: tabular-nums;}
.fer-footer {text-align: center; color: var(--body-text-color-subdued); font-size: .82rem;
  border-top: 1px solid var(--border-color-primary); padding-top: 12px;}
"""

# Gradio localizes its built-in strings (upload hints, footer, settings) from the
# browser language. Switch its locale to English before the components mount so
# the whole interface stays in one language.
APP_HEAD = """<script>
(() => {
  const core = performance
    .getEntriesByType("resource")
    .map((entry) => entry.name)
    .find((name) => /\\/assets\\/core-[^/?]+\\.js/.test(name));
  if (core) {
    import(core).then((module) => module.changeLocale && module.changeLocale("en")).catch(() => {});
  }
})();
</script>"""

DISCLAIMER = (
    "Predictions describe visible facial appearance only. They do not measure a person's internal "
    "emotional state and must not be used as the sole basis for decisions about people."
)
EMPTY_FACES = "No classified faces yet. Run an analysis to see per-face probabilities."


def build_theme():
    """Return the UI theme. Gradio 6 takes it in ``launch(theme=..., css=APP_CSS)``."""
    import gradio as gr

    return gr.themes.Soft(primary_hue="teal", secondary_hue="cyan", neutral_hue="slate")


def face_cards_html(summary: dict[str, Any], class_order: Sequence[str]) -> str:
    """Render one probability card per detected face, with bars in the fixed class order."""
    faces = list(summary.get("faces") or [])
    if not faces:
        return f'<div class="fer-empty">{escape(EMPTY_FACES)}</div>'
    cards = []
    for number, face in enumerate(faces, 1):
        expression = face.get("expression")
        score = f"detector {float(face.get('score', 0.0)):.2f}"
        if not expression:
            cards.append(
                f'<div class="fer-face missing"><div class="head"><span class="tag">Face {number}: '
                f'not classified</span><span class="meta">{score}</span></div>'
                '<div class="fer-empty">Face too small or alignment failed.</div></div>'
            )
            continue
        label = str(expression.get("label", ""))
        probabilities = expression.get("probabilities") or {}
        rows = []
        for name in class_order:
            value = min(max(float(probabilities.get(name, 0.0)), 0.0), 1.0)
            top = " top" if name == label else ""
            rows.append(
                f'<div class="fer-bar{top}"><span>{escape(name)}</span>'
                f'<div class="track"><div class="fill" style="width:{value * 100:.1f}%"></div></div>'
                f'<span class="pct">{value * 100:.1f}%</span></div>'
            )
        cards.append(
            f'<div class="fer-face"><div class="head"><span class="tag">Face {number}: {escape(label)}</span>'
            f'<span class="meta">{score}</span></div>' + "".join(rows) + "</div>"
        )
    return '<div class="fer-faces">' + "".join(cards) + "</div>"


def video_stats_html(summary: dict[str, Any]) -> str:
    """Render the headline numbers of a video run summary."""
    elapsed = summary.get("elapsed_seconds")
    items = (
        ("Frames", summary.get("frames")),
        ("Detection frames", summary.get("detection_frames")),
        ("Faces", summary.get("faces")),
        ("Time", None if elapsed is None else f"{float(elapsed):.1f} s"),
    )
    tiles = "".join(
        f'<div class="fer-stat"><div class="k">{escape(name)}</div><div class="v">{escape(str(value))}</div></div>'
        for name, value in items
        if value is not None
    )
    return f'<div class="fer-stats">{tiles}</div>' if tiles else ""


def model_card_html(info: AppInfo) -> str:
    chips = "".join(
        f'<span class="fer-chip">{index} · {escape(name)}</span>' for index, name in enumerate(info.class_order)
    )
    return (
        '<div class="fer-side"><h3>Model</h3><div class="fer-kv">'
        f'<span class="k">Detector</span><span class="v">{escape(Path(info.detector).name)}</span>'
        f'<span class="k">Backend</span><span class="v">{escape(info.expression_backend)}</span>'
        f'<span class="k">Weights</span><span class="v">{escape(Path(info.expression_model).name)}</span>'
        f'</div><h3>Class order</h3><div class="fer-chips">{chips}</div></div>'
    )


def analyze_image(controller: GradioController, image_rgb: np.ndarray | None, class_order: Sequence[str]):
    """UI wrapper around ``process_image`` that adds the per-face probability cards."""
    annotated, summary = controller.process_image(image_rgb)
    return annotated, face_cards_html(summary, class_order), summary


def analyze_webcam_frame(controller: GradioController, frame_rgb: np.ndarray | None, class_order: Sequence[str]):
    """UI wrapper around ``process_webcam_frame`` that adds the per-face probability cards."""
    annotated, summary = controller.process_webcam_frame(frame_rgb)
    return annotated, face_cards_html(summary, class_order), summary


def analyze_video(controller: GradioController, video: Any):
    """UI wrapper around ``process_video`` that adds the summary tiles."""
    output, summary = controller.process_video(video)
    return output, video_stats_html(summary), summary


def create_app(controller: GradioController, info: AppInfo):
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Install project requirements to run the Gradio demo") from exc

    class_order = tuple(info.class_order)
    empty_cards = face_cards_html({}, class_order)

    def on_image(image):
        if image is None:
            raise gr.Error("Please upload an image first.")
        try:
            return analyze_image(controller, image, class_order)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def on_video(video):
        if video is None:
            raise gr.Error("Please upload a video first.")
        try:
            return analyze_video(controller, video)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def on_frame(frame):
        return analyze_webcam_frame(controller, frame, class_order)

    with gr.Blocks(title="Facial Expression Recognition", analytics_enabled=False) as app:
        gr.HTML(
            '<div class="fer-band"><h1>Cross-Cultural Facial Expression Recognition</h1>'
            "<p>RetinaFace detection, five-point alignment and seven-class expression recognition "
            "for images, videos and live camera input.</p></div>"
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=230):
                gr.HTML(model_card_html(info))
                gr.HTML(f'<div class="fer-side fer-note"><h3>About the output</h3>{escape(DISCLAIMER)}</div>')
            with gr.Column(scale=4):
                with gr.Tabs():
                    with gr.Tab("Image"):
                        gr.Markdown(
                            "**1.** Upload or paste a photo  **2.** Click **Analyze image**  "
                            "**3.** Review the probabilities of every detected face below.",
                            elem_classes="fer-hint",
                        )
                        with gr.Row(equal_height=True):
                            image_input = gr.Image(
                                type="numpy", sources=["upload", "clipboard"], label="Input image"
                            )
                            image_output = gr.Image(type="numpy", label="Annotated result", interactive=False)
                        with gr.Row():
                            image_button = gr.Button("Analyze image", variant="primary", scale=3)
                            image_clear = gr.Button("Clear", scale=1)
                        image_cards = gr.HTML(empty_cards)
                        with gr.Accordion("Raw result (JSON)", open=False):
                            image_json = gr.JSON(label="Detections and probabilities")
                        image_button.click(
                            on_image, inputs=image_input, outputs=[image_output, image_cards, image_json]
                        )
                        image_clear.click(
                            lambda: (None, None, empty_cards, None),
                            outputs=[image_input, image_output, image_cards, image_json],
                        )

                    with gr.Tab("Video"):
                        gr.Markdown(
                            "**1.** Upload a video  **2.** Click **Analyze video**  "
                            "**3.** Play or download the annotated result. Long clips take longer to process.",
                            elem_classes="fer-hint",
                        )
                        with gr.Row(equal_height=True):
                            video_input = gr.Video(label="Input video")
                            video_output = gr.Video(label="Annotated video", interactive=False)
                        video_button = gr.Button("Analyze video", variant="primary")
                        video_stats = gr.HTML("")
                        with gr.Accordion("Run summary (JSON)", open=False):
                            video_json = gr.JSON(label="Run summary")
                        video_button.click(
                            on_video, inputs=video_input, outputs=[video_output, video_stats, video_json]
                        )

                    with gr.Tab("Webcam"):
                        gr.Markdown(
                            "**1.** Click the camera panel and allow access  **2.** Press record to start "
                            "streaming. Each frame is analyzed independently.",
                            elem_classes="fer-hint",
                        )
                        with gr.Row(equal_height=True):
                            webcam_input = gr.Image(
                                type="numpy",
                                sources=["webcam"],
                                streaming=True,
                                label="Camera",
                            )
                            webcam_output = gr.Image(
                                type="numpy", streaming=True, label="Live result", interactive=False
                            )
                        webcam_cards = gr.HTML(empty_cards)
                        with gr.Accordion("Latest frame (JSON)", open=False):
                            webcam_json = gr.JSON(label="Latest frame result")
                        webcam_input.stream(
                            on_frame,
                            inputs=webcam_input,
                            outputs=[webcam_output, webcam_cards, webcam_json],
                            time_limit=120,
                            stream_every=0.2,
                        )
        gr.HTML(f'<div class="fer-footer">{escape(DISCLAIMER)}</div>')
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


def launch_app(app: Any, args: Any, *, prevent_thread_lock: bool = False):
    """Launch with the required Gradio 6 theme, CSS and English locale in every entry point."""
    return app.queue(default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
        prevent_thread_lock=prevent_thread_lock,
        theme=build_theme(),
        css=APP_CSS,
        head=APP_HEAD,
    )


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
    launch_app(app, args)
    return app


if __name__ == "__main__":
    main()
