import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

from emotion_recognition.YOLO_train import train
from emotion_recognition.YOLO_train.losses import (
    FocalLoss,
    build_loss,
    class_counts,
    inverse_frequency_weights,
    sample_weights,
)
from emotion_recognition.YOLO_train.trainer import ImbalanceCriterion, make_trainer, parse_imbalance

CONFIG_DIR = Path(__file__).resolve().parents[1] / "emotion_recognition" / "YOLO_train" / "configs"
ABLATIONS = ("ce", "weighted_ce", "sampler", "focal", "focal_weighted")


class ImbalanceLossTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.logits = torch.randn(16, 7, generator=generator)
        self.targets = torch.randint(0, 7, (16,), generator=generator)

    def test_inverse_frequency_weights(self):
        weights = inverse_frequency_weights([100, 50, 25, 10, 10, 5, 1])
        self.assertAlmostEqual(float(weights.mean()), 1.0)
        self.assertTrue(np.all(np.diff(weights) >= 0))
        with self.assertRaises(ValueError):
            inverse_frequency_weights([10, 0, 5, 5, 5, 5, 5])

    def test_class_counts_rejects_out_of_range_targets(self):
        np.testing.assert_array_equal(class_counts([0, 1, 1, 6], 7), [1, 2, 0, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            class_counts([0, 7], 7)

    def test_focal_with_zero_gamma_matches_cross_entropy(self):
        weight = torch.rand(7) + 0.5
        focal = FocalLoss(gamma=0.0)(self.logits, self.targets)
        self.assertAlmostEqual(float(focal), float(F.cross_entropy(self.logits, self.targets)), places=5)
        smoothed = FocalLoss(gamma=0.0, label_smoothing=0.1)(self.logits, self.targets)
        reference = F.cross_entropy(self.logits, self.targets, label_smoothing=0.1 * 7 / 6)
        self.assertAlmostEqual(float(smoothed), float(reference), places=5)
        weighted = FocalLoss(gamma=0.0, weight=weight)(self.logits, self.targets)
        per_sample = F.cross_entropy(self.logits, self.targets, weight=weight, reduction="none")
        self.assertAlmostEqual(float(weighted), float(per_sample.mean()), places=5)

    def test_focal_down_weights_easy_samples(self):
        self.assertLess(
            float(FocalLoss(gamma=2.0)(self.logits, self.targets)),
            float(F.cross_entropy(self.logits, self.targets)),
        )

    def test_build_loss_variants(self):
        counts = [6, 4, 3, 40, 20, 5, 6]
        self.assertIsNone(build_loss("ce").weight)
        self.assertIsInstance(build_loss("focal"), FocalLoss)
        weighted = build_loss("weighted_ce", counts)
        np.testing.assert_allclose(weighted.weight.numpy(), inverse_frequency_weights(counts), rtol=1e-6)
        self.assertIsNotNone(build_loss("focal_weighted", counts).weight)
        with self.assertRaises(ValueError):
            build_loss("weighted_ce")
        with self.assertRaises(ValueError):
            build_loss("dice")

    def test_weighted_sampler_balances_classes(self):
        targets = np.array([3] * 400 + [4] * 200 + [0] * 60 + [1] * 40 + [2] * 30 + [5] * 50 + [6] * 60)
        weights = sample_weights(targets, 7)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights), num_samples=7000, replacement=True,
            generator=torch.Generator().manual_seed(0),
        )
        drawn = np.bincount(targets[list(sampler)], minlength=7) / 7000
        np.testing.assert_allclose(drawn, np.full(7, 1 / 7), atol=0.02)


class ImbalanceCriterionTests(unittest.TestCase):
    def test_criterion_wraps_loss_in_ultralytics_format(self):
        logits = torch.randn(4, 7, requires_grad=True)
        batch = {"cls": torch.tensor([0, 1, 2, 3])}
        loss, items = ImbalanceCriterion(FocalLoss(gamma=2.0))(logits, batch)
        self.assertEqual(loss.dim(), 0)
        self.assertIsNotNone(loss.grad_fn)
        value = items["loss"] if isinstance(items, dict) else items
        self.assertFalse(value.requires_grad)
        self.assertAlmostEqual(value.item(), loss.detach().item())


class ImbalanceConfigTests(unittest.TestCase):
    def test_parse_imbalance_defaults_and_validation(self):
        self.assertEqual(parse_imbalance({"loss": "focal"})["focal_gamma"], 2.0)
        with self.assertRaises(ValueError):
            parse_imbalance({"loss": "dice"})
        with self.assertRaises(ValueError):
            parse_imbalance({"alpha": 0.25})

    def test_make_trainer_binds_configuration(self):
        trainer_cls = make_trainer({"sampler": True, "loss": "focal_weighted"})
        self.assertTrue(trainer_cls.imbalance["sampler"])
        self.assertEqual(trainer_cls.imbalance["loss"], "focal_weighted")

    def test_ablation_configs_inherit_base(self):
        base = train.load_config(CONFIG_DIR / "emotion_domestic.yaml")
        self.assertNotIn("imbalance", base)
        expected = {
            "ce": (False, "ce"),
            "weighted_ce": (False, "weighted_ce"),
            "sampler": (True, "ce"),
            "focal": (False, "focal"),
            "focal_weighted": (False, "focal_weighted"),
        }
        for name in ABLATIONS:
            with self.subTest(config=name):
                cfg = train.load_config(CONFIG_DIR / "ablation" / f"{name}.yaml")
                self.assertEqual(cfg["data"], base["data"])
                self.assertEqual(cfg["lr0"], base["lr0"])
                self.assertEqual(cfg["name"], name)
                imbalance = parse_imbalance(cfg["imbalance"])
                self.assertEqual((imbalance["sampler"], imbalance["loss"]), expected[name])

    def test_imbalance_block_is_not_passed_to_ultralytics(self):
        cfg = train.load_config(CONFIG_DIR / "ablation" / "focal.yaml")
        _, args = train.build_train_args(cfg)
        self.assertNotIn("imbalance", args)
        self.assertNotIn("base", args)

    def test_cli_imbalance_overrides(self):
        args = train.parse_args(["--config", "x.yaml", "--loss", "focal", "--sampler", "--focal-gamma", "1.5"])
        overrides = {key: getattr(args, key) for key in train.IMBALANCE_OVERRIDE_KEYS}
        cfg = train.load_config(CONFIG_DIR / "emotion_domestic.yaml", imbalance_overrides=overrides)
        self.assertEqual(cfg["imbalance"], {"loss": "focal", "sampler": True, "focal_gamma": 1.5})
        self.assertIsNone(train.parse_args(["--config", "x.yaml"]).sampler)
        self.assertFalse(train.parse_args(["--config", "x.yaml", "--no-sampler"]).sampler)

    def test_trainer_selection(self):
        self.assertIsNone(train.build_trainer({"model": "m", "data": "d"}))
        self.assertTrue(train.build_trainer({"imbalance": {"loss": "focal"}}).imbalance["loss"] == "focal")
        with self.assertRaises(ValueError):
            train.build_trainer({"imbalance": {"loss": "focal"}, "device": "0,1"})

    def test_nested_base_paths_are_relative_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "nested"
            nested.mkdir()
            (Path(tmp) / "root.yaml").write_text("model: a.pt\ndata: d\nepochs: 5\n", encoding="utf-8")
            (nested / "child.yaml").write_text("base: ../root.yaml\nepochs: 1\n", encoding="utf-8")
            cfg = train.load_config(nested / "child.yaml")
        self.assertEqual(cfg, {"model": "a.pt", "data": "d", "epochs": 1})


if __name__ == "__main__":
    unittest.main()
