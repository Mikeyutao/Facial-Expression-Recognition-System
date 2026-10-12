import unittest
from pathlib import Path

import numpy as np

from emotion_recognition.YOLO_train.labels import (
    CLASS_NAMES,
    canonical_label,
    reorder_probs,
    yolo_to_project_index,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "emotion_recognition" / "YOLO_train" / "configs"

# Ultralytics sorts class folders alphabetically.
AFFECTNET_FOLDERS = sorted(["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"])
RAFDB_FOLDERS = sorted(["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"])
MMAFEDB_FOLDERS = sorted(["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"])


class YoloLabelTests(unittest.TestCase):
    def test_project_class_order(self):
        self.assertEqual(
            CLASS_NAMES, ("Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger")
        )

    def test_dataset_aliases_resolve(self):
        self.assertEqual(canonical_label("Happiness"), "Happy")
        self.assertEqual(canonical_label("Sadness"), "Sad")
        self.assertEqual(canonical_label("angry"), "Anger")
        self.assertEqual(canonical_label(" neutral "), "Neutral")

    def test_unsupported_label_is_rejected(self):
        with self.assertRaises(ValueError):
            canonical_label("Contempt")

    def test_alphabetical_yolo_order_maps_to_project_order(self):
        expected = [6, 5, 4, 1, 0, 2, 3]
        for folders in (AFFECTNET_FOLDERS, RAFDB_FOLDERS, MMAFEDB_FOLDERS):
            names = dict(enumerate(folders))
            self.assertEqual(yolo_to_project_index(names), expected)

    def test_reorder_single_vector(self):
        # One-hot on YOLO class 3 ("Happy" in alphabetical order).
        probs = np.eye(7)[3]
        reordered = reorder_probs(probs, AFFECTNET_FOLDERS)
        self.assertEqual(CLASS_NAMES[int(reordered.argmax())], "Happy")
        self.assertAlmostEqual(float(reordered.sum()), 1.0)

    def test_reorder_batch(self):
        probs = np.random.default_rng(0).dirichlet(np.ones(7), size=4)
        reordered = reorder_probs(probs, dict(enumerate(RAFDB_FOLDERS)))
        self.assertEqual(reordered.shape, (4, 7))
        for row, out in zip(probs, reordered):
            yolo_name = RAFDB_FOLDERS[int(row.argmax())]
            self.assertEqual(CLASS_NAMES[int(out.argmax())], canonical_label(yolo_name))

    def test_incomplete_class_set_is_rejected(self):
        with self.assertRaises(ValueError):
            yolo_to_project_index(["Anger", "Anger", "Fear", "Happy", "Neutral", "Sad", "Surprise"])
        with self.assertRaises(ValueError):
            reorder_probs(np.ones(6) / 6, AFFECTNET_FOLDERS[:6])


class YoloConfigTests(unittest.TestCase):
    def test_configs_define_required_fields(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML is not installed")

        required = {"model", "data", "project", "epochs", "batch", "imgsz", "optimizer", "lr0"}
        for name in ("rafdb.yaml", "affectnet.yaml"):
            with self.subTest(config=name):
                cfg = yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))
                self.assertTrue(required.issubset(cfg))
                self.assertFalse(Path(cfg["data"]).is_absolute())


if __name__ == "__main__":
    unittest.main()
