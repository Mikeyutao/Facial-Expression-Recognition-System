import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from emotion_recognition.YOLO_train import infer, train, val
from emotion_recognition.YOLO_train.labels import CLASS_NAMES

CONFIG_DIR = Path(__file__).resolve().parents[1] / "emotion_recognition" / "YOLO_train" / "configs"
# Ultralytics sorts class folders alphabetically.
YOLO_NAMES = dict(enumerate(["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]))


class MockTensor:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class MockYolo:
    """Stands in for ``ultralytics.YOLO`` without weights or data."""

    names = YOLO_NAMES

    def __init__(self, yolo_class=3):
        self.yolo_class = yolo_class
        self.predict_kwargs = None
        self.val_kwargs = None

    def predict(self, images, **kwargs):
        self.predict_kwargs = kwargs
        probs = np.full(7, 0.05)
        probs[self.yolo_class] = 0.7
        return [SimpleNamespace(probs=SimpleNamespace(data=MockTensor(probs))) for _ in images]

    def val(self, **kwargs):
        self.val_kwargs = kwargs
        return SimpleNamespace(top1=0.8, top5=0.99)


class YoloTrainConfigTests(unittest.TestCase):
    def test_config_overrides_and_path_resolution(self):
        cfg = train.load_config(CONFIG_DIR / "rafdb.yaml", {"epochs": 1, "device": "cpu", "batch": None})
        self.assertEqual(cfg["epochs"], 1)
        self.assertEqual(cfg["device"], "cpu")
        self.assertEqual(cfg["batch"], 96)

        model_name, args = train.build_train_args(cfg)
        self.assertEqual(model_name, "yolo11m-cls.pt")
        self.assertNotIn("model", args)
        self.assertEqual(Path(args["data"]), train.REPO_ROOT / "daaset" / "RAF-DB")
        self.assertTrue(Path(args["project"]).is_absolute())
        self.assertTrue(args["name"].startswith("train_"))

    def test_absolute_paths_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(train.resolve_path(tmp), Path(tmp))

    def test_missing_required_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text("model: yolo11s-cls.pt\nepochs: 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                train.load_config(path)

    def test_cli_arguments(self):
        args = train.parse_args(["--config", "cfg.yaml", "--epochs", "3", "--device", "0,1"])
        self.assertEqual(args.epochs, 3)
        self.assertEqual(args.device, "0,1")
        self.assertIsNone(args.batch)


class YoloValTests(unittest.TestCase):
    def test_missing_split_reports_existing_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "train_new").mkdir()
            (Path(tmp) / "val").mkdir()
            self.assertEqual(val.check_split(tmp, "val"), Path(tmp) / "val")
            with self.assertRaisesRegex(FileNotFoundError, "train_new"):
                val.check_split(tmp, "train")
            with self.assertRaises(ValueError):
                val.check_split(tmp, "holdout")

    def test_evaluate_returns_top1_top5(self):
        model = MockYolo()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "test").mkdir()
            metrics = val.evaluate(model, tmp, "test", batch=8, imgsz=224, device="cpu")
        self.assertEqual(metrics, {"top1": 0.8, "top5": 0.99})
        self.assertEqual(model.val_kwargs["split"], "test")
        self.assertEqual(model.val_kwargs["batch"], 8)


class YoloInferTests(unittest.TestCase):
    def test_single_image_uses_project_order(self):
        face = np.zeros((224, 224, 3), dtype=np.uint8)
        result = infer.predict_image(MockYolo(yolo_class=3), face, device="cpu")
        self.assertEqual(result["label"], "Happy")
        self.assertAlmostEqual(result["confidence"], 0.7, places=5)
        self.assertEqual(list(result["probs"]), list(CLASS_NAMES))

    def test_batch_prediction_shape(self):
        model = MockYolo(yolo_class=5)
        faces = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(3)]
        probs = infer.predict_probs(model, faces)
        self.assertEqual(probs.shape, (3, 7))
        self.assertTrue((probs.argmax(axis=1) == CLASS_NAMES.index("Sad")).all())
        self.assertEqual(model.predict_kwargs["imgsz"], 224)

    def test_empty_batch(self):
        self.assertEqual(infer.predict_probs(MockYolo(), []).shape, (0, 7))


if __name__ == "__main__":
    unittest.main()
