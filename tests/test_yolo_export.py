import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from emotion_recognition.YOLO_train import experiments
from emotion_recognition.YOLO_train.export import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_NAME,
    OUTPUT_NAME,
    ProjectInterfaceModel,
    export_onnx,
    preprocess,
    verify_onnx,
)
from emotion_recognition.YOLO_train.labels import CLASS_NAMES, reorder_probs

# Ultralytics sorts class folders alphabetically.
YOLO_NAMES = dict(enumerate(["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]))
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None


class TinyClassifier(nn.Module):
    """Stands in for a YOLO classification network: (probs, logits) in eval mode."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, 4, 3, stride=4)
        self.linear = nn.Linear(4, 7)
        self.last_input = None

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.last_input = x
        logits = self.linear(self.conv(x).mean(dim=(2, 3)))
        return logits.softmax(1), logits


class ExportInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.network = TinyClassifier().eval()
        self.model = ProjectInterfaceModel(self.network, YOLO_NAMES).eval()

    def test_output_is_reordered_to_project_order(self):
        x = torch.randn(3, 3, 32, 32)
        with torch.no_grad():
            wrapped = self.model(x).numpy()
            yolo_probs, _ = self.network(x * self.model.std + self.model.mean)
        np.testing.assert_allclose(wrapped, reorder_probs(yolo_probs.numpy(), YOLO_NAMES), atol=1e-6)
        np.testing.assert_allclose(wrapped.sum(axis=1), 1.0, atol=1e-6)

    def test_imagenet_normalization_is_undone(self):
        rgb = torch.rand(2, 3, 32, 32)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        with torch.no_grad():
            self.model((rgb - mean) / std)
        torch.testing.assert_close(self.network.last_input, rgb, atol=1e-6, rtol=0)

    def test_preprocess_matches_onnx_backend_convention(self):
        bgr = np.zeros((40, 50, 3), dtype=np.uint8)
        bgr[..., 2] = 255  # pure red in BGR
        batch = preprocess([bgr], imgsz=32)
        self.assertEqual(batch.shape, (1, 3, 32, 32))
        self.assertEqual(batch.dtype, np.float32)
        expected = (np.array([1.0, 0.0, 0.0], dtype=np.float32) - IMAGENET_MEAN) / IMAGENET_STD
        np.testing.assert_allclose(batch[0, :, 0, 0], expected, atol=1e-6)

    def test_preprocess_reads_image_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "face.png"
            # imencode + tofile also works for non-ASCII temp paths on Windows.
            cv2.imencode(".png", np.full((32, 32, 3), 128, dtype=np.uint8))[1].tofile(str(path))
            self.assertEqual(preprocess([path], imgsz=16).shape, (1, 3, 16, 16))
            with self.assertRaises(ValueError):
                preprocess([Path(tmp) / "missing.png"])

    @unittest.skipUnless(HAS_ONNXRUNTIME, "onnxruntime is not installed")
    def test_onnx_export_matches_pytorch_with_dynamic_batch(self):
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmp:
            path = export_onnx(self.model, Path(tmp) / "model.onnx", imgsz=32)
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.assertEqual([i.name for i in session.get_inputs()], [INPUT_NAME])
            self.assertEqual([o.name for o in session.get_outputs()], [OUTPUT_NAME])
            for batch in (1, 5):
                inputs = np.random.default_rng(batch).standard_normal((batch, 3, 32, 32)).astype(np.float32)
                self.assertLess(verify_onnx(self.model, path, inputs), 1e-4)

    @unittest.skipUnless(HAS_ONNXRUNTIME, "onnxruntime is not installed")
    def test_verify_onnx_detects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_onnx(self.model, Path(tmp) / "model.onnx", imgsz=32)
            other = ProjectInterfaceModel(TinyClassifier().eval(), YOLO_NAMES)
            with torch.no_grad():
                for p in other.network.parameters():
                    p.add_(1.0)
            inputs = np.random.default_rng(0).standard_normal((2, 3, 32, 32)).astype(np.float32)
            with self.assertRaises(RuntimeError):
                verify_onnx(other, path, inputs)


def write_metrics(path, accuracy, macro_f1, class_order=CLASS_NAMES):
    path.mkdir(parents=True)
    per_class = {name: {"precision": 0.5, "recall": 0.1 * (i + 1), "f1": 0.5, "support": 10}
                 for i, name in enumerate(CLASS_NAMES)}
    payload = {"accuracy": accuracy, "macro_recall": 0.4, "macro_f1": macro_f1,
               "per_class": per_class, "class_order": list(class_order)}
    (path / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")


class ExperimentTests(unittest.TestCase):
    def test_plan_uses_fixed_run_names(self):
        commands = experiments.plan_commands(device="cpu")
        trains = [c for c in commands if ".YOLO_train.train" in c]
        evals = [c for c in commands if "evaluation.cli" in c]
        exports = [c for c in commands if ".YOLO_train.export" in c]
        # Five ablations plus AffectNet and RAF-DB baselines (Emotion-Domestic reuses the ce run).
        self.assertEqual(len(trains), 7)
        self.assertEqual(len(evals), 5 + 9)
        self.assertEqual(len(exports), 3)
        self.assertTrue(all("--device cpu" in c for c in trains + evals))
        self.assertIn(experiments.ablation_weights("ce"), experiments.baseline_weights("emotion_domestic"))
        self.assertIn("--name baseline", next(c for c in trains if "rafdb.yaml" in c))

    def test_summarize_fills_tables_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "root", Path(tmp) / "results"
            write_metrics(root / experiments.ablation_report_dir("focal"), 0.81, 0.62)
            write_metrics(root / experiments.cross_report_dir("rafdb", "affectnet"), 0.55, 0.43)
            missing = experiments.summarize(root, out)

            self.assertEqual(len(missing), 5 + 9 - 2)
            rows = {row["config"]: row for row in experiments.ablation_rows(root)}
            self.assertEqual(rows["focal"]["macro_f1"], 0.62)
            self.assertAlmostEqual(rows["focal"]["recall_Anger"], 0.7)
            self.assertIsNone(rows["ce"]["macro_f1"])
            matrix = experiments.cross_matrix(root)
            self.assertEqual(matrix["rafdb"]["affectnet"], 0.43)
            self.assertIsNone(matrix["affectnet"]["rafdb"])

            text = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("| `focal` | 0.8100 | 0.4000 | 0.6200 |", text)
            self.assertIn("| RAF-DB | 0.4300 | - | - |", text)
            self.assertTrue((out / "ablation.csv").is_file())
            self.assertTrue((out / "cross_dataset_macro_f1.csv").is_file())

    def test_unexpected_class_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report"
            write_metrics(report, 0.5, 0.5, class_order=sorted(CLASS_NAMES))
            with self.assertRaises(ValueError):
                experiments.load_metrics(report)


if __name__ == "__main__":
    unittest.main()
