"""P3-M5 model-comparison, Gradio adapter and end-to-end contracts."""

from __future__ import annotations

import gc
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from demo.combined.gradio_app import AppInfo, GradioController, create_app
from emotion_recognition.YOLO_train.labels import CLASS_NAMES
from evaluation.model_comparison import model_artifact_size_bytes, run_comparison


def write_metrics(path: Path, accuracy: float, macro_f1: float) -> None:
    path.mkdir(parents=True)
    (path / "metrics.json").write_text(
        json.dumps(
            {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "class_order": list(CLASS_NAMES),
            }
        ),
        encoding="utf-8",
    )


class ModelComparisonTests(unittest.TestCase):
    def test_cpu_and_gpu_manifests_include_complete_fusion_export(self):
        root = Path(__file__).resolve().parents[1]
        for filename, device in (
            ("model_candidates.json", "cpu"),
            ("model_candidates_gpu.json", "cuda"),
        ):
            manifest = json.loads((root / "evaluation" / filename).read_text(encoding="utf-8"))
            fusion = next(candidate for candidate in manifest["candidates"] if candidate["name"] == "fusion")
            self.assertEqual(fusion["backend"], "onnx")
            self.assertEqual(fusion["weights"], "models/fusion/best_model.onnx")
            self.assertEqual(fusion["image_size"], 224)
            self.assertEqual(fusion["device"], device)

    def test_model_size_includes_onnx_external_tensor_data(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "model.onnx"
            tensor = numpy_helper.from_array(
                np.arange(128, dtype=np.float32), name="weight"
            )
            graph = helper.make_graph(
                [helper.make_node("Identity", ["input"], ["output"])],
                "external-size",
                [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
                [tensor],
            )
            model = helper.make_model(graph)
            onnx.save_model(
                model,
                str(weights),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="model.onnx.data",
                size_threshold=0,
            )
            external = root / "model.onnx.data"
            self.assertTrue(external.is_file())
            self.assertEqual(
                model_artifact_size_bytes(weights),
                weights.stat().st_size + external.stat().st_size,
            )

    def test_comparison_ranks_by_cross_dataset_macro_f1_and_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model, scores in {
                "balanced": ((0.80, 0.72), (0.70, 0.68)),
                "accuracy_only": ((0.92, 0.65), (0.80, 0.60)),
            }.items():
                for dataset, (accuracy, f1) in zip(("set-a", "set-b"), scores):
                    write_metrics(root / "reports" / model / dataset, accuracy, f1)
                (root / f"{model}.onnx").write_bytes(b"model" + model.encode())
            manifest = {
                "root": ".",
                "candidates": [
                    {
                        "name": model,
                        "backend": "onnx",
                        "weights": f"{model}.onnx",
                        "reports": {
                            dataset: f"reports/{model}/{dataset}"
                            for dataset in ("set-a", "set-b")
                        },
                    }
                    for model in ("balanced", "accuracy_only")
                ],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            summaries, top_ranked, output = run_comparison(
                manifest_path, root / "output", benchmark=False
            )
            self.assertEqual(len(summaries), 2)
            self.assertEqual(top_ranked.name, "balanced")
            self.assertTrue((output / "model_comparison.csv").is_file())
            self.assertTrue((output / "cross_dataset_metrics.csv").is_file())
            self.assertTrue((output / "comparison.json").is_file())
            self.assertNotIn(b"\r\n", (output / "model_comparison.csv").read_bytes())
            self.assertNotIn(b"\r\n", (output / "cross_dataset_metrics.csv").read_bytes())
            self.assertNotIn(b"\r\n", (output / "comparison.json").read_bytes())
            self.assertNotIn(b"\r\n", (output / "README.md").read_bytes())
            self.assertIn("Benchmark metric leader: balanced", (output / "README.md").read_text())
            self.assertIn(
                "not selection of a final deployment model",
                (output / "README.md").read_text(),
            )

    def test_comparison_rejects_incomparable_dataset_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_metrics(root / "one", 0.8, 0.7)
            write_metrics(root / "two", 0.8, 0.7)
            (root / "a.onnx").touch()
            (root / "b.onnx").touch()
            manifest = {
                "candidates": [
                    {"name": "a", "backend": "onnx", "weights": "a.onnx", "reports": {"A": "one"}},
                    {"name": "b", "backend": "onnx", "weights": "b.onnx", "reports": {"B": "two"}},
                ]
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same named evaluation datasets"):
                run_comparison(path, root / "output", benchmark=False)


class FakeRunner:
    def __init__(self):
        self.image_calls = []
        self.video_calls = []

    def process_image(self, *, image_numpy, input_color):
        self.image_calls.append((image_numpy.copy(), input_color))
        bgr = np.zeros_like(image_numpy)
        bgr[:, :] = (10, 20, 30)
        return {
            "source": "image",
            "frame_index": None,
            "read_count": None,
            "timestamp_ms": None,
            "is_detection_frame": True,
            "frame_bgr": bgr,
            "detections": np.empty((0, 15), dtype=np.float32),
            "faces": [],
            "face_errors": [],
            "expression_inference_ms": 0.0,
        }

    def run_video(self, source, output):
        self.video_calls.append((source, output))
        Path(output).write_bytes(b"video")
        return {"mode": "video", "frames": 2, "output_path": str(output)}


class GradioAdapterTests(unittest.TestCase):
    def test_image_and_webcam_callbacks_preserve_ui_color_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner()
            controller = GradioController(runner, output_dir=tmp)
            image = np.zeros((8, 9, 3), dtype=np.uint8)
            annotated, summary = controller.process_image(image)
            self.assertEqual(runner.image_calls[0][1], "rgb")
            self.assertEqual(tuple(annotated[0, 0]), (30, 20, 10))
            self.assertEqual(summary["faces"], [])
            waiting, state = controller.process_webcam_frame(None)
            self.assertIsNone(waiting)
            self.assertEqual(state["status"], "waiting for camera frame")

    def test_video_callback_uses_unique_managed_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.mp4"
            source.write_bytes(b"input")
            runner = FakeRunner()
            controller = GradioController(runner, output_dir=root / "outputs")
            output, summary = controller.process_video(str(source))
            self.assertTrue(Path(output).is_file())
            self.assertNotEqual(Path(output), source)
            self.assertEqual(summary["frames"], 2)

    def test_complete_app_builds_three_input_modes(self):
        # Gradio/AnyIO may defer cleanup of temporary event loops until garbage
        # collection when a Blocks instance is inspected without being launched.
        # Keep the third-party ResourceWarning local to this configuration-only test.
        with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp:
            warnings.filterwarnings("ignore", category=ResourceWarning)
            controller = GradioController(FakeRunner(), output_dir=tmp)
            app = create_app(controller, AppInfo("detector.pth", "onnx", "expression.onnx"))
            try:
                config = app.get_config_file()
                component_types = [component["type"] for component in config["components"]]
                self.assertIn("tabs", component_types)
                self.assertGreaterEqual(component_types.count("image"), 4)
                self.assertGreaterEqual(component_types.count("video"), 2)
            finally:
                app.close()
                del app
                gc.collect()


if __name__ == "__main__":
    unittest.main()
