"""Gradio interface for the unified P3 facial-expression pipeline.

The UI is deliberately a thin adapter: model loading and inference remain in
``backend.runner``, while this module handles RGB/BGR conversion, temporary
video outputs and Gradio events.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from html import escape
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Sequence
import uuid

import cv2
import numpy as np

from demo.combined.backend.runner import UnifiedRunner, build_expression_predictor, frame_summary

# The high-frame-rate webcam mode keeps the camera preview in the browser and
# only posts compressed frames here; the reply carries detections, not pixels.
LIVE_FRAME_ROUTE = "/fer/live/frame"
MAX_LIVE_FRAME_BYTES = 4 * 1024 * 1024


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
    model_label: str = ""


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

    def process_live_frame(self, encoded: bytes) -> dict[str, Any]:
        """Classify one JPEG/PNG camera frame and return detections without an annotated image."""
        frame_bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Could not decode the camera frame")
        started = time.perf_counter()
        with self._lock:
            result = self.runner.process_image(image_numpy=frame_bgr, input_color="bgr")
        summary = frame_summary(result)
        summary.update(
            width=int(frame_bgr.shape[1]),
            height=int(frame_bgr.shape[0]),
            server_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return summary

    def set_expression_predictor(self, predictor: Any) -> None:
        """Swap the expression classifier between requests; the face detector stays loaded."""
        with self._lock:
            self.runner.expression_predictor = predictor

    def process_video(self, video: Any) -> tuple[str, dict[str, Any]]:
        source = _media_path(video)
        output = self.output_dir / f"video-{uuid.uuid4().hex}.mp4"
        with self._lock:
            summary = self.runner.run_video(source, output)
        return str(output), summary


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_MANIFEST = REPO_ROOT / "evaluation" / "model_candidates.json"
# Display names for the manifest entries; unknown entries fall back to their manifest name.
MODEL_LABELS = {
    "fusion": "Fusion (four CNNs, stacked)",
    "cnn-dann": "CNN (domain adaptation)",
    "cnn-finetune-96": "CNN (Emotion-Domestic fine-tune)",
    "cnn-rafdb-85": "CNN (RAF-DB)",
    "cnn-65-8": "CNN (AffectNet)",
    "yolo-rafdb": "YOLO11m (RAF-DB)",
    "yolo-affectnet-enhanced": "YOLO11m (AffectNet)",
}


@dataclass(frozen=True)
class ModelOption:
    name: str
    label: str
    backend: str
    weights: str
    image_size: int = 224
    architecture: str | None = None
    drop_rate: float = 0.0


def _same_file(left: str | Path, right: str | Path) -> bool:
    return os.path.normcase(str(Path(left).resolve())) == os.path.normcase(str(Path(right).resolve()))


def load_model_options(manifest: str | Path) -> list[ModelOption]:
    """Read the expression models of an evaluation manifest, skipping entries whose weights are absent."""
    path = Path(manifest).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    root = (path.parent / payload.get("root", ".")).resolve()
    options = []
    for entry in payload.get("candidates", []):
        weights = Path(entry["weights"]).expanduser()
        weights = (weights if weights.is_absolute() else root / weights).resolve()
        if not weights.is_file():
            continue
        name = str(entry["name"])
        options.append(
            ModelOption(
                name=name,
                label=MODEL_LABELS.get(name, name),
                backend=str(entry["backend"]).lower(),
                weights=str(weights),
                image_size=int(entry.get("image_size", 224)),
                architecture=entry.get("architecture"),
                drop_rate=float(entry.get("drop_rate", 0.0)),
            )
        )
    return options


def startup_model_options(args: Any) -> tuple[list[ModelOption], str]:
    """Return the selectable models and the name of the one given on the command line."""
    options = []
    if args.model_manifest:
        manifest = Path(args.model_manifest).expanduser()
        if manifest.is_file():
            options = load_model_options(manifest)
        else:
            print(f"Model manifest not found, model switching disabled: {manifest}")
    for option in options:
        if option.backend == args.expression_backend and _same_file(option.weights, args.expression_weights):
            return options, option.name
    weights = Path(args.expression_weights).expanduser().resolve()
    startup = ModelOption(
        name="startup",
        label=f"{args.expression_backend}: {weights.parent.name}/{weights.name}",
        backend=args.expression_backend,
        weights=str(weights),
        image_size=args.image_size,
        architecture=args.architecture,
        drop_rate=args.drop_rate,
    )
    return [startup, *options], startup.name


class ModelSwitcher:
    """Switch the controller's expression classifier at runtime.

    Each classifier is loaded on first use and kept, so switching back is instant.
    """

    def __init__(
        self,
        controller: GradioController,
        options: Sequence[ModelOption],
        *,
        active: str,
        device: str = "auto",
        loader: Any = None,
    ):
        self.controller = controller
        self.options = {option.name: option for option in options}
        if active not in self.options:
            raise ValueError(f"Unknown active model: {active}")
        self.active = active
        self.device = device
        self._loader = loader or self._build_predictor
        self._loaded = {active: controller.runner.expression_predictor}
        self._lock = threading.Lock()

    def _build_predictor(self, option: ModelOption) -> Any:
        return build_expression_predictor(
            argparse.Namespace(
                expression_backend=option.backend,
                expression_weights=option.weights,
                expression_device=self.device,
                image_size=option.image_size,
                architecture=option.architecture,
                drop_rate=option.drop_rate,
            )
        )

    @property
    def current(self) -> ModelOption:
        return self.options[self.active]

    def choices(self) -> list[tuple[str, str]]:
        return [(option.label, option.name) for option in self.options.values()]

    def select(self, name: str) -> ModelOption:
        option = self.options.get(name)
        if option is None:
            raise ValueError(f"Unknown model: {name}")
        with self._lock:
            predictor = self._loaded.get(name)
            if predictor is None:
                predictor = self._loader(option)
                self._loaded[name] = predictor
            self.controller.set_expression_predictor(predictor)
            self.active = name
        return option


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
/* Keep tall (portrait) media inside the viewport instead of stretching the page. */
.fer-media video {max-height: min(480px, 70vh); width: 100%; object-fit: contain; background: #0b1215;}
.fer-media img {max-height: min(480px, 70vh); max-width: 100%; width: auto; object-fit: contain;}
.fer-live {display: flex; flex-direction: column; gap: 12px;}
.fer-live-bar {display: flex; align-items: center; gap: 10px; flex-wrap: wrap;}
.fer-live-btn {padding: 7px 16px; border-radius: 8px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--border-color-primary); background: var(--block-background-fill);
  color: var(--body-text-color);}
.fer-live-btn.primary {background: var(--primary-500); border-color: var(--primary-500); color: #fff;}
.fer-live-btn:disabled {opacity: .45; cursor: default;}
.fer-live-status {font-size: .88rem; color: var(--body-text-color-subdued);}
.fer-live-stage {position: relative; border-radius: 12px; overflow: hidden; background: #0b1215;
  min-height: 240px; display: flex; align-items: center; justify-content: center;}
.fer-live-stage video {display: block; width: 100%; height: auto; transform: scaleX(-1);}
.fer-live-stage canvas {position: absolute; left: 0; top: 0; pointer-events: none;}
.fer-live-stage .idle {position: absolute; color: #94a3b8; font-size: .92rem;}
"""

# Gradio localizes its built-in strings (upload hints, footer, settings) from
# ``navigator.language`` while the page boots, before ``launch(head=...)`` scripts
# are injected. This tag goes into the served HTML itself so it runs first and the
# whole interface stays in English.
ENGLISH_LOCALE_SCRIPT = (
    '<script>for (const [key, value] of [["language", "en"], ["languages", ["en"]]]) '
    "Object.defineProperty(navigator, key, {configurable: true, get: () => value});</script>"
)


class EnglishLocaleMiddleware:
    """ASGI middleware that inserts ``ENGLISH_LOCALE_SCRIPT`` at the top of HTML pages."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["method"] != "GET":
            await self.app(scope, receive, send)
            return
        held: dict[str, Any] = {}
        chunks: list[bytes] = []

        async def send_with_locale(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = dict(message.get("headers", []))
                html = headers.get(b"content-type", b"").startswith(b"text/html")
                if html and b"content-encoding" not in headers:
                    held["start"] = message
                    return
            elif "start" in held and message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if message.get("more_body"):
                    return
                body = b"".join(chunks).replace(b"<head>", b"<head>" + ENGLISH_LOCALE_SCRIPT.encode(), 1)
                start = held.pop("start")
                headers = [(k, v) for k, v in start["headers"] if k.lower() != b"content-length"]
                headers.append((b"content-length", str(len(body)).encode()))
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": body})
                return
            await send(message)

        await self.app(scope, receive, send_with_locale)


APP_HEAD = r"""<script>
// High-frame-rate webcam mode: the browser shows the camera at its native rate and
// draws the latest detections on a canvas, while frames go to the backend one at a time.
(() => {
  const COLORS = ["#14b8a6", "#f59e0b", "#6366f1", "#ef4444", "#22c55e", "#ec4899"];
  const MAX_SIDE = 640;
  const state = {root: null, stream: null, running: false, result: null, latency: null,
    shown: [], analysed: [], cardsAt: 0, statsAt: 0};
  const q = (sel) => state.root && state.root.querySelector(sel);
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const esc = (text) => String(text).replace(/[&<>"']/g, (c) =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
  const visible = () => state.root && state.root.isConnected && state.root.offsetParent !== null;
  const setText = (sel, text) => { const el = q(sel); if (el) el.textContent = text; };
  const perSecond = (times) => {
    const now = performance.now();
    while (times.length && now - times[0] > 1000) times.shift();
    return times.length;
  };

  function cardsHtml(faces) {
    if (!faces.length) return `<div class="fer-empty">${esc(state.root.dataset.empty)}</div>`;
    const classes = JSON.parse(state.root.dataset.classes);
    return '<div class="fer-faces">' + faces.map((face, i) => {
      const score = `detector ${Number(face.score).toFixed(2)}`;
      const e = face.expression;
      if (!e) {
        return `<div class="fer-face missing"><div class="head"><span class="tag">Face ${i + 1}: ` +
          `not classified</span><span class="meta">${score}</span></div></div>`;
      }
      const rows = classes.map((name) => {
        const value = Math.min(Math.max(Number((e.probabilities || {})[name] || 0), 0), 1) * 100;
        return `<div class="fer-bar${name === e.label ? " top" : ""}"><span>${esc(name)}</span>` +
          `<div class="track"><div class="fill" style="width:${value.toFixed(1)}%"></div></div>` +
          `<span class="pct">${value.toFixed(1)}%</span></div>`;
      }).join("");
      return `<div class="fer-face"><div class="head"><span class="tag">Face ${i + 1}: ${esc(e.label)}` +
        `</span><span class="meta">${score}</span></div>${rows}</div>`;
    }).join("") + "</div>";
  }

  function updateStats() {
    const now = performance.now();
    if (now - state.statsAt < 250) return;
    state.statsAt = now;
    setText('[data-stat="display"]', `${perSecond(state.shown)}`);
    setText('[data-stat="analysis"]', `${perSecond(state.analysed)}`);
    setText('[data-stat="latency"]', state.latency == null ? "-" : `${Math.round(state.latency)} ms`);
    setText('[data-stat="faces"]', state.result ? `${state.result.faces.length}` : "-");
  }

  function drawOverlay() {
    const video = q("video"), canvas = q("canvas");
    const w = video.clientWidth, h = video.clientHeight, dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const result = state.result;
    if (!result || !result.width) return;
    const sx = w / result.width, sy = h / result.height;
    ctx.font = "600 14px sans-serif";
    result.faces.forEach((face, i) => {
      const [x1, y1, x2, y2] = face.bbox;
      // The preview is mirrored like a selfie camera, so mirror the boxes too.
      const left = w - x2 * sx, top = y1 * sy, bw = (x2 - x1) * sx, bh = (y2 - y1) * sy;
      const color = COLORS[i % COLORS.length];
      const e = face.expression;
      const label = e ? `${i + 1} ${e.label} ${(e.confidence * 100).toFixed(0)}%` : `${i + 1} not classified`;
      const tagWidth = ctx.measureText(label).width + 12, tagTop = top >= 24 ? top - 24 : top + bh;
      ctx.lineWidth = 3;
      ctx.strokeStyle = color;
      ctx.strokeRect(left, top, bw, bh);
      ctx.fillStyle = color;
      ctx.fillRect(left - 1.5, tagTop, tagWidth, 22);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, left + 4.5, tagTop + 16);
    });
  }

  function render() {
    if (!state.running) return;
    if (!visible()) { stop("Camera stopped because the panel was hidden."); return; }
    drawOverlay();
    updateStats();
    requestAnimationFrame(render);
  }

  function countFrames(video) {
    if (!video.requestVideoFrameCallback) return;
    const tick = () => { if (!state.running) return; state.shown.push(performance.now()); video.requestVideoFrameCallback(tick); };
    video.requestVideoFrameCallback(tick);
  }

  async function analyse() {
    const video = q("video"), grab = document.createElement("canvas");
    while (state.running) {
      // Checked here as well because animation frames pause while the page is not painted.
      if (!visible()) { stop("Camera stopped because the panel was hidden."); break; }
      updateStats();
      if (!video.videoWidth) { await sleep(30); continue; }
      const scale = Math.min(1, MAX_SIDE / Math.max(video.videoWidth, video.videoHeight));
      grab.width = Math.round(video.videoWidth * scale);
      grab.height = Math.round(video.videoHeight * scale);
      grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
      const frame = await new Promise((done) => grab.toBlob(done, "image/jpeg", 0.8));
      const started = performance.now();
      try {
        const response = await fetch(state.root.dataset.route, {method: "POST", body: frame,
          headers: {"Content-Type": "image/jpeg"}});
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
        if (!state.running) break;
        state.result = payload;
        state.latency = performance.now() - started;
        state.analysed.push(performance.now());
        setText(".fer-live-status", "Live");
        if (performance.now() - state.cardsAt > 250) {
          state.cardsAt = performance.now();
          q(".fer-live-cards").innerHTML = cardsHtml(payload.faces);
        }
      } catch (error) {
        setText(".fer-live-status", `Analysis unavailable: ${error.message}`);
        await sleep(1000);
      }
    }
  }

  function setButtons(running) {
    q('[data-fer-live="start"]').disabled = running;
    q('[data-fer-live="stop"]').disabled = !running;
    q(".idle").style.display = running ? "none" : "";
  }

  async function start(root) {
    if (state.running) return;
    state.root = root;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setText(".fer-live-status", "Camera access needs localhost or HTTPS.");
      return;
    }
    setText(".fer-live-status", "Requesting camera access...");
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({audio: false,
        video: {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30}}});
    } catch (error) {
      setText(".fer-live-status", `Camera unavailable: ${error.message}`);
      return;
    }
    const video = q("video");
    video.srcObject = state.stream;
    await video.play();
    Object.assign(state, {running: true, result: null, latency: null, shown: [], analysed: []});
    setButtons(true);
    setText(".fer-live-status", "Starting analysis...");
    countFrames(video);
    requestAnimationFrame(render);
    analyse();
  }

  function stop(message) {
    if (!state.root) return;
    state.running = false;
    if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
    q("video").srcObject = null;
    const canvas = q("canvas");
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    state.result = null;
    setButtons(false);
    setText(".fer-live-status", message || "Camera off");
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest && event.target.closest("[data-fer-live]");
    if (!button) return;
    if (button.dataset.ferLive === "start") start(button.closest(".fer-live"));
    else stop();
  });
})();
</script>"""

DISCLAIMER = (
    "Predictions describe visible facial appearance only. They do not measure a person's internal "
    "emotional state and must not be used as the sole basis for decisions about people."
)
EMPTY_FACES = "No classified faces yet. Run an analysis to see per-face probabilities."
WEBCAM_HIGH_FPS = "High frame rate"
WEBCAM_STANDARD = "Standard"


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


def live_panel_html(class_order: Sequence[str]) -> str:
    """Static markup of the high-frame-rate webcam panel; the script in ``APP_HEAD`` drives it."""
    tiles = "".join(
        f'<div class="fer-stat"><div class="k">{escape(name)}</div><div class="v" data-stat="{key}">-</div></div>'
        for key, name in (
            ("display", "Camera FPS"),
            ("analysis", "Analysis FPS"),
            ("latency", "Latency"),
            ("faces", "Faces"),
        )
    )
    return (
        f'<div class="fer-live" data-route="{escape(LIVE_FRAME_ROUTE.lstrip("/"))}" '
        f'data-classes="{escape(json.dumps(list(class_order)))}" data-empty="{escape(EMPTY_FACES)}">'
        '<div class="fer-live-bar">'
        '<button type="button" class="fer-live-btn primary" data-fer-live="start">Start camera</button>'
        '<button type="button" class="fer-live-btn" data-fer-live="stop" disabled>Stop</button>'
        '<span class="fer-live-status">Camera off</span></div>'
        '<div class="fer-live-stage"><video muted playsinline></video><canvas></canvas>'
        '<span class="idle">Press Start camera and allow access to begin.</span></div>'
        f'<div class="fer-stats">{tiles}</div>'
        f'<div class="fer-live-cards"><div class="fer-empty">{escape(EMPTY_FACES)}</div></div></div>'
    )


def model_card_html(info: AppInfo) -> str:
    chips = "".join(
        f'<span class="fer-chip">{index} · {escape(name)}</span>' for index, name in enumerate(info.class_order)
    )
    label = f'<span class="k">Model</span><span class="v">{escape(info.model_label)}</span>' if info.model_label else ""
    return (
        f'<div class="fer-side"><h3>Model</h3><div class="fer-kv">{label}'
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


def _json_default(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else str(value)


def live_routes(controller: GradioController) -> list[Any]:
    """FastAPI routes behind the high-frame-rate webcam mode, mounted next to Gradio's own."""
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import Response
    from starlette.routing import Route

    def reply(payload: dict[str, Any], status_code: int = 200) -> Response:
        body = json.dumps(payload, default=_json_default)
        return Response(body, status_code=status_code, media_type="application/json")

    async def live_frame(request: Any) -> Response:
        encoded = await request.body()
        if not encoded:
            return reply({"error": "Empty camera frame"}, 400)
        if len(encoded) > MAX_LIVE_FRAME_BYTES:
            return reply({"error": "Camera frame is too large"}, 413)
        try:
            summary = await run_in_threadpool(controller.process_live_frame, encoded)
        except ValueError as exc:
            return reply({"error": str(exc)}, 400)
        return reply(summary)

    return [Route(LIVE_FRAME_ROUTE, live_frame, methods=["POST"])]


def model_info(info: AppInfo, option: ModelOption) -> AppInfo:
    """Card details for ``option`` with the detector of ``info``."""
    return replace(info, expression_backend=option.backend, expression_model=option.weights, model_label=option.label)


def create_app(controller: GradioController, info: AppInfo, models: ModelSwitcher | None = None):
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

    def on_model(name):
        try:
            option = models.select(name)
        except Exception as exc:  # loading may fail on a missing runtime or a damaged file
            gr.Warning(f"Could not load the selected model: {exc}")
            return gr.update(value=models.active), model_card_html(model_info(info, models.current))
        gr.Info(f"Expression model: {option.label}")
        return gr.update(), model_card_html(model_info(info, option))

    with gr.Blocks(title="Facial Expression Recognition", analytics_enabled=False) as app:
        gr.HTML(
            '<div class="fer-band"><h1>Cross-Cultural Facial Expression Recognition</h1>'
            "<p>RetinaFace detection, five-point alignment and seven-class expression recognition "
            "for images, videos and live camera input.</p></div>"
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=230):
                switchable = models is not None and len(models.options) > 1
                if switchable:
                    info = model_info(info, models.current)
                    model_select = gr.Dropdown(
                        choices=models.choices(),
                        value=models.active,
                        label="Expression model",
                        info="Applies to images, videos and the webcam. A model loads on first use.",
                    )
                model_card = gr.HTML(model_card_html(info))
                if switchable:
                    model_select.change(on_model, inputs=model_select, outputs=[model_select, model_card])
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
                                type="numpy",
                                sources=["upload", "clipboard"],
                                label="Input image",
                                elem_classes="fer-media",
                            )
                            image_output = gr.Image(
                                type="numpy", label="Annotated result", interactive=False, elem_classes="fer-media"
                            )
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
                            video_input = gr.Video(label="Input video", elem_classes="fer-media")
                            video_output = gr.Video(label="Annotated video", interactive=False, elem_classes="fer-media")
                        video_button = gr.Button("Analyze video", variant="primary")
                        video_stats = gr.HTML("")
                        with gr.Accordion("Run summary (JSON)", open=False):
                            video_json = gr.JSON(label="Run summary")
                        video_button.click(
                            on_video, inputs=video_input, outputs=[video_output, video_stats, video_json]
                        )

                    with gr.Tab("Webcam"):
                        webcam_mode = gr.Radio(
                            [WEBCAM_HIGH_FPS, WEBCAM_STANDARD],
                            value=WEBCAM_HIGH_FPS,
                            label="Mode",
                            info="High frame rate keeps the camera preview in the browser and overlays "
                            "the latest result. Standard sends every analyzed frame back as an image.",
                        )
                        with gr.Column(visible=True) as high_fps_panel:
                            gr.Markdown(
                                "**1.** Press **Start camera** and allow access  **2.** Boxes and labels "
                                "follow the live preview  **3.** Press **Stop** to release the camera.",
                                elem_classes="fer-hint",
                            )
                            gr.HTML(live_panel_html(class_order))
                        with gr.Column(visible=False) as standard_panel:
                            gr.Markdown(
                                "**1.** Click the camera panel and allow access  **2.** Press record to "
                                "start streaming. Each frame is analyzed independently.",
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
                        webcam_mode.change(
                            lambda mode: (
                                gr.update(visible=mode == WEBCAM_HIGH_FPS),
                                gr.update(visible=mode != WEBCAM_HIGH_FPS),
                            ),
                            inputs=webcam_mode,
                            outputs=[high_fps_panel, standard_panel],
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
    parser.add_argument(
        "--model-manifest",
        default=str(DEFAULT_MODEL_MANIFEST),
        help="Evaluation manifest listing the expression models offered in the UI; empty disables switching",
    )

    parser.add_argument("--output-dir", default="runs/gradio")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser


def launch_app(
    app: Any,
    args: Any,
    *,
    prevent_thread_lock: bool = False,
    controller: GradioController | None = None,
):
    """Launch with the required Gradio 6 theme, CSS and English locale in every entry point.

    Passing ``controller`` also serves the high-frame-rate webcam endpoint.
    """
    from starlette.middleware import Middleware

    app_kwargs: dict[str, Any] = {"middleware": [Middleware(EnglishLocaleMiddleware)]}
    if controller is not None:
        app_kwargs["routes"] = live_routes(controller)
    return app.queue(default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
        prevent_thread_lock=prevent_thread_lock,
        theme=build_theme(),
        css=APP_CSS,
        head=APP_HEAD,
        app_kwargs=app_kwargs,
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
    options, active = startup_model_options(args)
    models = ModelSwitcher(controller, options, active=active, device=args.expression_device)
    app = create_app(controller, info, models)
    print(json.dumps({"server": f"http://{args.server_name}:{args.server_port}", **info.__dict__}, default=list))
    launch_app(app, args, controller=controller)
    return app


if __name__ == "__main__":
    main()
