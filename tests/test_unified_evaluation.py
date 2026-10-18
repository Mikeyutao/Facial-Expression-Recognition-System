import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emotion_recognition.YOLO_train.labels import CLASS_NAMES
from evaluation.core import compute_metrics, evaluate_samples, save_report, validate_probabilities
from evaluation.dataset import ImageSample, collect_image_samples
from evaluation.predictors import _checkpoint_state_dict


class UnifiedMetricTests(unittest.TestCase):
    def test_perfect_metrics_use_all_seven_classes(self):
        targets = np.arange(7)
        result = compute_metrics(targets, targets)
        self.assertEqual(result.sample_count, 7)
        self.assertEqual(result.accuracy, 1.0)
        self.assertEqual(result.macro_recall, 1.0)
        self.assertEqual(result.macro_f1, 1.0)
        self.assertEqual(result.confusion_matrix, np.eye(7, dtype=int).tolist())

    def test_macro_metrics_keep_missing_classes_in_denominator(self):
        result = compute_metrics([0, 0], [0, 0])
        self.assertEqual(result.accuracy, 1.0)
        self.assertAlmostEqual(result.macro_recall, 1 / 7)
        self.assertAlmostEqual(result.macro_f1, 1 / 7)
        self.assertEqual(result.per_class["Happy"]["support"], 0)

    def test_invalid_probabilities_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_probabilities(np.zeros((2, 6)))
        bad = np.zeros((1, 7))
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_probabilities(bad)


class DatasetTests(unittest.TestCase):
    def test_alias_folders_map_to_project_order(self):
        aliases = ("Neutral", "Happiness", "Sadness", "Surprise", "Fear", "Disgust", "angry")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in aliases:
                class_dir = root / folder
                class_dir.mkdir()
                (class_dir / "sample.jpg").touch()
            samples = collect_image_samples(root)
        self.assertEqual(sorted(sample.target for sample in samples), list(range(7)))
        self.assertEqual({sample.label for sample in samples}, set(CLASS_NAMES))

    def test_unsupported_nonempty_folder_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in CLASS_NAMES:
                class_dir = root / label
                class_dir.mkdir()
                (class_dir / "sample.jpg").touch()
            extra = root / "Contempt"
            extra.mkdir()
            (extra / "sample.jpg").touch()
            with self.assertRaisesRegex(ValueError, "Contempt"):
                collect_image_samples(root)


class EvaluationPipelineTests(unittest.TestCase):
    def test_batches_and_report_outputs(self):
        samples = [ImageSample(Path(f"{label}.jpg"), index, label) for index, label in enumerate(CLASS_NAMES)]
        calls = []

        def predictor(paths):
            calls.append(list(paths))
            rows = np.full((len(paths), 7), 0.01, dtype=np.float32)
            for row, path in zip(rows, paths):
                row[CLASS_NAMES.index(Path(path).stem)] = 0.94
            return rows

        result, predictions, probabilities = evaluate_samples(samples, predictor, batch_size=3)
        self.assertEqual([len(call) for call in calls], [3, 3, 1])
        self.assertEqual(result.accuracy, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            output = save_report(result, samples, predictions, probabilities, tmp, {"backend": "mock"})
            expected = {
                "metrics.json",
                "per_class_metrics.csv",
                "predictions.csv",
                "confusion_matrix.csv",
                "confusion_matrix.png",
                "confusion_matrix_normalized.csv",
                "confusion_matrix_normalized.png",
            }
            self.assertTrue(expected.issubset(path.name for path in output.iterdir()))
            payload = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["class_order"], list(CLASS_NAMES))
            self.assertEqual(payload["metadata"]["backend"], "mock")

    def test_dann_checkpoint_extracts_backbone_only(self):
        import torch

        checkpoint = {
            "model_state_dict": {
                "module.backbone.conv.weight": torch.ones(1),
                "module.domain_classifier.net.0.weight": torch.ones(1),
            }
        }
        self.assertEqual(list(_checkpoint_state_dict(checkpoint)), ["conv.weight"])


if __name__ == "__main__":
    unittest.main()
