import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from demo.combined.backend.runner import UnifiedRunner, build_parser, frame_summary
from demo.combined.backend.visualization import annotate_frame
from evaluation.predictors import OnnxPredictor


def make_result(*, detection=True, aligned=True, source="image", frame_index=None):
    face = {
        "detection_index": 0,
        "bbox": np.array([2, 3, 20, 22], dtype=np.float32),
        "score": 0.91,
        "landmarks": np.array([5, 7, 16, 7, 10, 12, 7, 18, 15, 18], dtype=np.float32),
        "cropped_bgr": np.zeros((20, 18, 3), dtype=np.uint8),
        "aligned_bgr": np.zeros((224, 224, 3), dtype=np.uint8) if aligned else None,
    }
    return {
        "source": source,
        "frame_index": frame_index,
        "read_count": None if frame_index is None else frame_index + 1,
        "timestamp_ms": None,
        "is_detection_frame": detection,
        "frame_bgr": np.zeros((32, 40, 3), dtype=np.uint8),
        "detections": np.zeros((1, 15), dtype=np.float32) if detection else None,
        "faces": [face] if detection else [],
        "face_errors": [],
        "media_fps": 20.0,
        "media_total_frames": 2,
    }


class FakePredictor:
    def __init__(self):
        self.calls = []

    def __call__(self, images):
        self.calls.append(images)
        probabilities = np.full((len(images), 7), 0.01, dtype=np.float32)
        probabilities[:, 1] = 0.94
        return probabilities


class FakeWriter:
    def __init__(self):
        self.frames = []
        self.released = False

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.predictor = FakePredictor()
        self.args = Namespace()
        self.runner = UnifiedRunner(object(), {}, "cpu", self.predictor, self.args)

    def test_classification_and_annotation_contract(self):
        original = make_result()
        result = self.runner.classify_frame(original)
        expression = result["faces"][0]["expression"]
        self.assertEqual(expression["class_id"], 1)
        self.assertEqual(expression["label"], "Happy")
        self.assertAlmostEqual(expression["confidence"], 0.94, places=5)
        self.assertNotIn("expression", original["faces"][0])
        self.assertEqual(len(self.predictor.calls), 1)

        annotated = annotate_frame(result)
        self.assertEqual(annotated.shape, original["frame_bgr"].shape)
        self.assertFalse(np.array_equal(annotated, original["frame_bgr"]))
        summary = frame_summary(result)
        json.dumps(summary)

    def test_alignment_failure_skips_expression_model(self):
        result = self.runner.classify_frame(make_result(aligned=False))
        self.assertNotIn("expression", result["faces"][0])
        self.assertEqual(result["expression_inference_ms"], 0.0)
        self.assertEqual(self.predictor.calls, [])

    def test_image_mode_writes_artifact_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "result.jpg"
            with patch(
                "demo.combined.backend.runner.process_image_input",
                return_value=make_result(),
            ):
                summary = self.runner.run_image("input.jpg", output)
            self.assertTrue(output.is_file())
            self.assertTrue(Path(str(output) + ".json").is_file())
            self.assertEqual(summary["faces"][0]["expression"]["label"], "Happy")

    def test_video_mode_writes_every_frame_and_releases(self):
        detection = self.runner.classify_frame(make_result(source="video", frame_index=0))
        skipped = make_result(detection=False, source="video", frame_index=1)
        writer = FakeWriter()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "result.mp4"
            def fake_transcode(_annotated, destination, **_kwargs):
                Path(destination).write_bytes(b"browser-compatible-video")

            with patch.object(self.runner, "iter_video", return_value=iter((detection, skipped))), patch(
                "demo.combined.backend.runner._open_video_writer", return_value=writer
            ), patch(
                "demo.combined.backend.runner.transcode_browser_mp4",
                side_effect=fake_transcode,
            ):
                summary = self.runner.run_video("input.mp4", output)
            lines = Path(str(output) + ".jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(output.read_bytes(), b"browser-compatible-video")
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["detection_frames"], 1)
        self.assertEqual(summary["faces"], 1)
        self.assertEqual(summary["video_codec"], "h264")
        self.assertEqual(len(writer.frames), 2)
        self.assertTrue(writer.released)
        self.assertEqual(len(lines), 2)

    def test_webcam_respects_max_frames_without_display(self):
        closed = []

        def results():
            try:
                yield make_result(source="webcam", frame_index=0)
                yield make_result(source="webcam", frame_index=1)
            finally:
                closed.append(True)

        with patch.object(self.runner, "iter_webcam", return_value=results()):
            summary = self.runner.run_webcam(display=False, max_frames=1)
        self.assertEqual(summary["frames"], 1)
        self.assertEqual(summary["output_path"], None)
        self.assertEqual(closed, [True])

    def test_parser_exposes_all_three_modes(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "--mode", "image",
                "--input", "face.jpg",
                "--detector-weights", "retina.pth",
                "--expression-backend", "onnx",
                "--expression-weights", "model.onnx",
            ]
        )
        self.assertEqual(args.mode, "image")
        self.assertEqual(args.expression_backend, "onnx")


class FakeOnnxInput:
    name = "input"
    shape = [1, 3, 224, 224]


class FakeOnnxSession:
    def __init__(self, path, providers):
        self.path = path
        self.providers = providers
        self.batch_shapes = []

    def get_inputs(self):
        return [FakeOnnxInput()]

    def get_providers(self):
        return self.providers

    def run(self, _outputs, feed):
        batch = feed["input"]
        self.batch_shapes.append(batch.shape)
        logits = np.zeros((len(batch), 7), dtype=np.float32)
        logits[:, 2] = 4.0
        return [logits]


class FakeDynamicOnnxInput:
    name = "input"
    shape = [None, 3, 224, 224]


class FakeDynamicOnnxSession(FakeOnnxSession):
    def get_inputs(self):
        return [FakeDynamicOnnxInput()]

    def run(self, _outputs, feed):
        batch = feed["input"]
        if len(batch) != 1:
            raise RuntimeError("exported graph has an internal batch-1 reshape")
        return super().run(_outputs, feed)


class OnnxPredictorTests(unittest.TestCase):
    def test_explicit_cuda_rejects_cpu_fallback(self):
        def factory(path, providers):
            return FakeOnnxSession(path, ["CPUExecutionProvider"])

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.onnx"
            model_path.touch()
            with self.assertRaisesRegex(RuntimeError, "fell back"):
                OnnxPredictor(model_path, device="cuda", session_factory=factory)

    def test_static_batch_model_processes_multiple_faces(self):
        sessions = []

        def factory(path, providers):
            session = FakeOnnxSession(path, providers)
            sessions.append(session)
            return session

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.onnx"
            model_path.touch()
            predictor = OnnxPredictor(model_path, session_factory=factory)
            images = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(2)]
            probabilities = predictor(images)
        self.assertEqual(probabilities.shape, (2, 7))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue((probabilities.argmax(axis=1) == 2).all())
        self.assertEqual(sessions[0].batch_shapes, [(1, 3, 224, 224), (1, 3, 224, 224)])

    def test_dynamic_batch_metadata_uses_safe_single_face_batches(self):
        sessions = []

        def factory(path, providers):
            session = FakeDynamicOnnxSession(path, providers)
            sessions.append(session)
            return session

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.onnx"
            model_path.touch()
            predictor = OnnxPredictor(model_path, session_factory=factory)
            images = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(2)]
            probabilities = predictor(images)
        self.assertEqual(probabilities.shape, (2, 7))
        self.assertEqual(sessions[0].batch_shapes, [(1, 3, 224, 224), (1, 3, 224, 224)])


if __name__ == "__main__":
    unittest.main()
