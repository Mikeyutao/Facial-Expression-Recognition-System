"""Presentation helpers of the Gradio demo (probability cards, summaries, wrappers)."""

from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import numpy as np

from demo.combined.gradio_app import (
    APP_HEAD,
    DISCLAIMER,
    ENGLISH_LOCALE_SCRIPT,
    LIVE_FRAME_ROUTE,
    EnglishLocaleMiddleware,
    AppInfo,
    GradioController,
    ModelOption,
    ModelSwitcher,
    analyze_image,
    analyze_video,
    analyze_webcam_frame,
    build_parser,
    create_app,
    face_cards_html,
    launch_app,
    live_panel_html,
    live_routes,
    load_model_options,
    model_card_html,
    startup_model_options,
    video_stats_html,
)
from emotion_recognition.YOLO_train.labels import CLASS_NAMES


def face(label, probabilities, score=0.99):
    return {
        "detection_index": 0,
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "score": score,
        "expression": {
            "class_id": CLASS_NAMES.index(label),
            "label": label,
            "confidence": probabilities[label],
            "probabilities": probabilities,
        },
    }


HAPPY = dict(zip(CLASS_NAMES, (0.04, 0.82, 0.02, 0.07, 0.01, 0.02, 0.02)))
NEUTRAL = dict(zip(CLASS_NAMES, (0.61, 0.05, 0.18, 0.03, 0.06, 0.03, 0.04)))


class StubRunner:
    def __init__(self, faces):
        self.faces = faces

    def process_image(self, *, image_numpy, input_color):
        return {"source": "image", "frame_bgr": image_numpy.copy(), "faces": self.faces, "face_errors": []}

    def annotate(self, result):
        return result["frame_bgr"]

    def run_video(self, source, output):
        Path(output).write_bytes(b"video")
        return {"mode": "video", "frames": 20, "detection_frames": 10, "faces": 18, "elapsed_seconds": 1.234}


class FaceCardTests(unittest.TestCase):
    def test_one_card_per_face_with_bars_in_project_order(self):
        html = face_cards_html({"faces": [face("Happy", HAPPY), face("Neutral", NEUTRAL)]}, CLASS_NAMES)
        self.assertEqual(html.count('class="fer-face"'), 2)
        self.assertIn("Face 1: Happy", html)
        self.assertIn("Face 2: Neutral", html)
        self.assertEqual(html.count('class="fer-bar'), 14)
        first_card = html.split("Face 2")[0]
        positions = [first_card.index(f"<span>{name}</span>") for name in CLASS_NAMES]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('width:82.0%', html)
        self.assertEqual(first_card.count("fer-bar top"), 1)

    def test_empty_and_unclassified_faces(self):
        self.assertIn("No classified faces yet", face_cards_html({}, CLASS_NAMES))
        self.assertIn("No classified faces yet", face_cards_html({"status": "waiting"}, CLASS_NAMES))
        missing = {"detection_index": 0, "bbox": [0, 0, 5, 5], "score": 0.8, "expression": None}
        html = face_cards_html({"faces": [missing, face("Happy", HAPPY)]}, CLASS_NAMES)
        self.assertIn("Face 1: not classified", html)
        self.assertIn("Face 2: Happy", html)

    def test_values_are_clamped_and_escaped(self):
        odd = dict(HAPPY, Happy=1.7, Sad=-0.2)
        html = face_cards_html({"faces": [face("Happy", odd)]}, CLASS_NAMES)
        self.assertIn("width:100.0%", html)
        self.assertNotIn("-20.0%", html)
        bad = face("Happy", HAPPY)
        bad["expression"]["label"] = "<script>"
        self.assertNotIn("<script>", face_cards_html({"faces": [bad]}, CLASS_NAMES))


class SummaryTests(unittest.TestCase):
    def test_video_stats(self):
        html = video_stats_html({"frames": 20, "detection_frames": 10, "faces": 18, "elapsed_seconds": 1.234})
        for text in ("Frames", ">20<", "Detection frames", ">18<", "1.2 s"):
            self.assertIn(text, html)
        self.assertEqual(video_stats_html({"mode": "video"}), "")

    def test_model_card_shows_file_names_and_class_ids(self):
        html = model_card_html(AppInfo("models/detector.pth", "onnx", "runs/x/best.onnx"))
        self.assertIn("detector.pth", html)
        self.assertNotIn("models/", html)
        self.assertIn("best.onnx", html)
        for index, name in enumerate(CLASS_NAMES):
            self.assertIn(f"{index} · {name}", html)
        self.assertIn("internal", DISCLAIMER)


class WrapperTests(unittest.TestCase):
    def test_launch_helper_always_passes_theme_and_css(self):
        app = MagicMock()
        queued = app.queue.return_value
        expected = object()
        queued.launch.return_value = expected
        args = Namespace(server_name="127.0.0.1", server_port=7860, share=False)
        theme = object()
        with patch("demo.combined.gradio_app.build_theme", return_value=theme):
            result = launch_app(app, args, prevent_thread_lock=True)

        self.assertIs(result, expected)
        app.queue.assert_called_once_with(default_concurrency_limit=1)
        queued.launch.assert_called_once_with(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            show_error=True,
            prevent_thread_lock=True,
            theme=theme,
            css=__import__("demo.combined.gradio_app", fromlist=["APP_CSS"]).APP_CSS,
            head=APP_HEAD,
            app_kwargs=ANY,
        )
        app_kwargs = queued.launch.call_args.kwargs["app_kwargs"]
        self.assertEqual([item.cls for item in app_kwargs["middleware"]], [EnglishLocaleMiddleware])
        self.assertNotIn("routes", app_kwargs)

    def test_html_pages_get_the_english_locale_script_first(self):
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse
        from fastapi.testclient import TestClient
        from starlette.middleware import Middleware

        server = FastAPI(middleware=[Middleware(EnglishLocaleMiddleware)])
        server.get("/")(lambda: HTMLResponse("<html><head><title>x</title></head></html>"))
        server.get("/data")(lambda: JSONResponse({"head": "<head>"}))
        client = TestClient(server)

        page = client.get("/")
        self.assertTrue(page.text.startswith("<html><head>" + ENGLISH_LOCALE_SCRIPT + "<title>"))
        self.assertEqual(int(page.headers["content-length"]), len(page.content))
        self.assertEqual(client.get("/data").json(), {"head": "<head>"})
        self.assertIn('"language", "en"', ENGLISH_LOCALE_SCRIPT)

    def test_launch_helper_mounts_live_route_when_given_a_controller(self):
        app = MagicMock()
        args = Namespace(server_name="127.0.0.1", server_port=7860, share=False)
        with tempfile.TemporaryDirectory() as tmp:
            controller = GradioController(StubRunner([]), output_dir=tmp)
            launch_app(app, args, controller=controller)
        routes = app.queue.return_value.launch.call_args.kwargs["app_kwargs"]["routes"]
        self.assertEqual([route.path for route in routes], [LIVE_FRAME_ROUTE])

    def test_wrappers_keep_controller_outputs_and_add_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = GradioController(StubRunner([face("Happy", HAPPY)]), output_dir=tmp)
            image = np.zeros((8, 9, 3), dtype=np.uint8)
            expected_image, expected_summary = controller.process_image(image)
            annotated, cards, summary = analyze_image(controller, image, CLASS_NAMES)
            np.testing.assert_array_equal(annotated, expected_image)
            self.assertEqual(summary, expected_summary)
            self.assertIn("Face 1: Happy", cards)

            annotated, cards, summary = analyze_webcam_frame(controller, None, CLASS_NAMES)
            self.assertIsNone(annotated)
            self.assertEqual(summary["status"], "waiting for camera frame")
            self.assertIn("No classified faces yet", cards)

            source = Path(tmp) / "input.mp4"
            source.write_bytes(b"input")
            output, stats, summary = analyze_video(controller, str(source))
            self.assertTrue(Path(output).is_file())
            self.assertIn("1.2 s", stats)
            self.assertEqual(summary["frames"], 20)


class LiveModeTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.controller = GradioController(StubRunner([face("Happy", HAPPY)]), output_dir=self._tmp.name)
        self.client = TestClient(FastAPI(routes=live_routes(self.controller)))

    @staticmethod
    def jpeg(width=64, height=48):
        import cv2

        return cv2.imencode(".jpg", np.zeros((height, width, 3), dtype=np.uint8))[1].tobytes()

    def test_frame_returns_detections_without_pixels(self):
        response = self.client.post(LIVE_FRAME_ROUTE, content=self.jpeg(), headers={"Content-Type": "image/jpeg"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual((payload["width"], payload["height"]), (64, 48))
        self.assertEqual(payload["faces"][0]["expression"]["label"], "Happy")
        self.assertIn("server_ms", payload)
        self.assertNotIn("frame_bgr", payload)

    def test_bad_frames_are_rejected(self):
        self.assertEqual(self.client.post(LIVE_FRAME_ROUTE, content=b"").status_code, 400)
        response = self.client.post(LIVE_FRAME_ROUTE, content=b"not an image")
        self.assertEqual(response.status_code, 400)
        self.assertIn("decode", response.json()["error"])

    def test_panel_carries_route_classes_and_controls(self):
        html = live_panel_html(CLASS_NAMES)
        self.assertIn(f'data-route="{LIVE_FRAME_ROUTE.lstrip("/")}"', html)
        self.assertIn("&quot;Neutral&quot;", html)
        for text in ('data-fer-live="start"', 'data-fer-live="stop"', "<video", "<canvas", 'data-stat="analysis"'):
            self.assertIn(text, html)
        self.assertIn("data-fer-live", APP_HEAD)


class ModelSwitchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        for relative in ("models/fusion.onnx", "runs/yolo/best.pt"):
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_bytes(b"weights")
        self.manifest = self.root / "evaluation" / "candidates.json"
        self.manifest.parent.mkdir()
        candidates = [
            {"name": "fusion", "backend": "onnx", "weights": "models/fusion.onnx"},
            {"name": "yolo-rafdb", "backend": "YOLO", "weights": "runs/yolo/best.pt", "image_size": 320},
            {"name": "missing", "backend": "onnx", "weights": "models/absent.onnx"},
        ]
        self.manifest.write_text(__import__("json").dumps({"root": "..", "candidates": candidates}), encoding="utf-8")

    def args(self, weights, manifest=None):
        return build_parser().parse_args(
            ["--detector-weights", "d.pth", "--expression-backend", "onnx", "--expression-weights", str(weights),
             "--model-manifest", str(self.manifest if manifest is None else manifest)]
        )

    def test_manifest_entries_resolve_against_root_and_skip_missing_weights(self):
        options = load_model_options(self.manifest)
        self.assertEqual([option.name for option in options], ["fusion", "yolo-rafdb"])
        self.assertEqual(options[0].label, "Fusion (four CNNs, stacked)")
        self.assertEqual(Path(options[1].weights), (self.root / "runs/yolo/best.pt").resolve())
        self.assertEqual((options[1].backend, options[1].image_size), ("yolo", 320))

    def test_startup_model_is_matched_or_added(self):
        options, active = startup_model_options(self.args(self.root / "models/fusion.onnx"))
        self.assertEqual((active, len(options)), ("fusion", 2))

        options, active = startup_model_options(self.args(self.root / "other.onnx"))
        self.assertEqual(active, "startup")
        self.assertEqual([option.name for option in options], ["startup", "fusion", "yolo-rafdb"])

        options, active = startup_model_options(self.args(self.root / "other.onnx", manifest=""))
        self.assertEqual(([option.name for option in options], active), (["startup"], "startup"))

    def test_switcher_swaps_and_reuses_predictors(self):
        initial = object()
        runner = MagicMock(expression_predictor=initial)
        controller = GradioController(runner, output_dir=self._tmp.name)
        loaded = []

        def loader(option):
            loaded.append(option.name)
            return f"predictor:{option.name}"

        options = [ModelOption("a", "Model A", "onnx", "a.onnx"), ModelOption("b", "Model B", "yolo", "b.pt")]
        switcher = ModelSwitcher(controller, options, active="a", loader=loader)
        self.assertEqual(switcher.choices(), [("Model A", "a"), ("Model B", "b")])

        self.assertEqual(switcher.select("b").label, "Model B")
        self.assertEqual(runner.expression_predictor, "predictor:b")
        switcher.select("a")
        self.assertIs(runner.expression_predictor, initial)
        switcher.select("b")
        self.assertEqual((loaded, switcher.active), (["b"], "b"))
        with self.assertRaises(ValueError):
            switcher.select("unknown")

    def test_app_offers_a_model_dropdown_and_names_the_active_model(self):
        import gc
        import warnings

        controller = GradioController(MagicMock(expression_predictor=object()), output_dir=self._tmp.name)
        options = [ModelOption("a", "Model A", "onnx", "a.onnx"), ModelOption("b", "Model B", "yolo", "b.pt")]
        switcher = ModelSwitcher(controller, options, active="b", loader=lambda option: object())
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ResourceWarning)
            app = create_app(controller, AppInfo("detector.pth", "onnx", "a.onnx"), switcher)
            try:
                components = app.get_config_file()["components"]
                dropdown = next(item for item in components if item["type"] == "dropdown")
                self.assertEqual(dropdown["props"]["value"], "b")
                self.assertEqual([choice[1] for choice in dropdown["props"]["choices"]], ["a", "b"])
                cards = [item["props"].get("value", "") for item in components if item["type"] == "html"]
                self.assertTrue(any("Model B" in card and "b.pt" in card for card in cards))
            finally:
                app.close()
                del app
                gc.collect()


if __name__ == "__main__":
    unittest.main()
