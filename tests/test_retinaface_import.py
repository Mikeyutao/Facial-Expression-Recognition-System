import unittest

import torch

from Pytorch_Retinaface.data.config import cfg_mnet, cfg_re50
from Pytorch_Retinaface.models.retinaface import RetinaFace


class RetinaFaceImportTests(unittest.TestCase):
    def test_network_configurations_load(self):
        required_fields = {"name", "pretrain", "return_layers", "in_channel", "out_channel"}
        self.assertTrue(required_fields.issubset(cfg_mnet))
        self.assertTrue(required_fields.issubset(cfg_re50))
        self.assertFalse(cfg_mnet["pretrain"])
        self.assertFalse(cfg_re50["pretrain"])

    def test_mobilenet_test_model_initializes_on_cpu(self):
        model = RetinaFace(cfg=cfg_mnet, phase="test")
        self._assert_model_structure(model, "test")

    def test_resnet50_test_model_initializes_on_cpu(self):
        model = RetinaFace(cfg=cfg_re50, phase="test")
        self._assert_model_structure(model, "test")

    def _assert_model_structure(self, model, phase):
        self.assertEqual(model.phase, phase)
        self.assertEqual(len(model.ClassHead), 3)
        self.assertEqual(len(model.BboxHead), 3)
        self.assertEqual(len(model.LandmarkHead), 3)
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertEqual(model.ClassHead[0].num_anchors, 2)
        self.assertIsInstance(model, torch.nn.Module)


if __name__ == "__main__":
    unittest.main()
