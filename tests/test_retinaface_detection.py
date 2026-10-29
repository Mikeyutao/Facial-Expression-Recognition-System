from argparse import Namespace
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from Pytorch_Retinaface.data.config import cfg_mnet
from Pytorch_Retinaface.detect import crop_faces
from Pytorch_Retinaface.layers.functions.prior_box import PriorBox
from Pytorch_Retinaface.models.retinaface import RetinaFace
from Pytorch_Retinaface.utils.box_utils import decode, decode_landm
from Pytorch_Retinaface.utils.nms.py_cpu_nms import py_cpu_nms
from demo.combined.backend.expression_recognition import align_face, is_alignment_candidate
from demo.combined.backend.face_detection import _cached_priors, detect_faces, load_model, prepare_detector


class MockDetector(torch.nn.Module):
    def __init__(self, score):
        super().__init__()
        self.score = score
        self.first_score = None
        self._retinaface_checkpoint_loaded = True
        self.last_input = None
        self.grad_enabled = None

    def forward(self, image):
        self.last_input = image.clone()
        self.grad_enabled = torch.is_grad_enabled()
        count = len(PriorBox(cfg_mnet, image_size=image.shape[-2:]).forward())
        loc = torch.zeros(1, count, 4)
        conf = torch.zeros(1, count, 2)
        conf[:, :, 1] = self.score
        if self.first_score is not None:
            conf[:, 0, 1] = self.first_score
        landms = torch.zeros(1, count, 10)
        return loc, conf, landms


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(
            confidence_threshold=0.02, top_k=5000,
            nms_threshold=0.4, keep_top_k=750,
        )

    def test_forward_anchor_counts_on_irregular_and_regular_images(self):
        net = RetinaFace(cfg_mnet, phase="test").eval()
        with torch.inference_mode():
            for height, width in ((65, 97), (160, 160)):
                with self.subTest(size=(height, width)):
                    priors = PriorBox(cfg_mnet, (height, width)).forward()
                    loc, conf, landms = net(torch.zeros(1, 3, height, width))
                    count = 328 if (height, width) == (65, 97) else 1050
                    self.assertEqual(priors.shape, (count, 4))
                    self.assertEqual(loc.shape, (1, count, 4))
                    self.assertEqual(conf.shape, (1, count, 2))
                    self.assertEqual(landms.shape, (1, count, 10))
                    self.assertTrue(torch.allclose(conf.sum(-1), torch.ones(1, count), atol=1e-6))
                    self.assertEqual(loc.device.type, "cpu")

    def test_priors_are_reused_per_frame_shape(self):
        first = _cached_priors(cfg_mnet, 48, 64, torch.device("cpu"))
        self.assertIs(_cached_priors(cfg_mnet, 48, 64, torch.device("cpu")), first)
        self.assertTrue(torch.equal(first, PriorBox(cfg_mnet, (48, 64)).forward()))
        other = _cached_priors(cfg_mnet, 64, 48, torch.device("cpu"))
        self.assertEqual(len(other), len(PriorBox(cfg_mnet, (64, 48)).forward()))
        self.assertIsNot(other, first)

    def test_decode_zero_offsets(self):
        prior = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
        boxes = decode(torch.zeros(1, 4), prior, cfg_mnet["variance"])
        points = decode_landm(torch.zeros(1, 10), prior, cfg_mnet["variance"])
        torch.testing.assert_close(boxes, torch.tensor([[0.4, 0.3, 0.6, 0.7]]))
        torch.testing.assert_close(points, torch.tensor([[0.5, 0.5] * 5]))

    def test_nms_overlap_separation_and_empty(self):
        dets = np.array([[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8],
                         [30, 30, 40, 40, 0.7]], dtype=np.float32)
        self.assertEqual(py_cpu_nms(dets, 0.4), [0, 2])
        self.assertEqual(py_cpu_nms(np.empty((0, 5), dtype=np.float32), 0.4), [])
        touching = np.array([[0, 0, 10, 10, 0.9], [10, 10, 20, 20, 0.8]], dtype=np.float32)
        self.assertEqual(py_cpu_nms(touching, 0.0), [0])  # Original +1 area convention.

    def test_detection_threshold_empty_shape_and_input_normalization(self):
        image = np.full((16, 16, 3), (104, 117, 123), dtype=np.float32)
        original = image.copy()
        net = MockDetector(0.02)
        dets = detect_faces(net, cfg_mnet, torch.device("cpu"), image, self.args)
        self.assertEqual(dets.shape, (0, 15))
        self.assertEqual(dets.dtype, np.float32)
        self.assertFalse(net.grad_enabled)
        self.assertTrue(torch.equal(net.last_input, torch.zeros(1, 3, 16, 16)))
        np.testing.assert_array_equal(image, original)

        net.score = 0.03
        dets = detect_faces(net, cfg_mnet, torch.device("cpu"), image, self.args)
        self.assertEqual(dets.shape[1], 15)
        self.assertGreater(len(dets), 0)
        self.assertTrue(np.isfinite(dets).all())

        net.score = 0.02
        net.first_score = 0.03
        dets = detect_faces(net, cfg_mnet, torch.device("cpu"), image, self.args)
        self.assertEqual(dets.shape, (1, 15))
        np.testing.assert_allclose(dets[0, :4], [-4, -4, 12, 12], atol=1e-6)
        np.testing.assert_allclose(dets[0, 5:], [4, 4] * 5, atol=1e-6)

    def test_detector_rejects_random_weights_and_bad_images(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        net = MockDetector(0.5)
        del net._retinaface_checkpoint_loaded
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            detect_faces(net, cfg_mnet, torch.device("cpu"), image, self.args)
        for invalid in (None, np.empty((0, 16, 3)), np.zeros((16, 16)),
                        np.zeros((16, 16, 4)), np.full((16, 16, 3), np.nan),
                        np.empty((16, 16, 3), dtype=object)):
            with self.subTest(shape=getattr(invalid, "shape", None)):
                with self.assertRaises(ValueError):
                    detect_faces(net, cfg_mnet, torch.device("cpu"), invalid, self.args)

    def test_checkpoint_errors_and_full_prefixed_state_dict(self):
        model = torch.nn.Linear(2, 2)
        with self.assertRaises(FileNotFoundError):
            load_model(model, Path("missing_retinaface_checkpoint.pth"))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mock.pth"
            torch.save({"state_dict": {"module.weight": model.weight.detach().clone()}}, path)
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_model(model, path)
            self.assertFalse(getattr(model, "_retinaface_checkpoint_loaded", False))
            state = {"module." + k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": state}, path)
            self.assertIs(load_model(model, path), model)
            self.assertTrue(model._retinaface_checkpoint_loaded)

    def test_prepare_detector_missing_weights(self):
        args = Namespace(network="mobile0.25", trained_model="missing_retinaface_checkpoint.pth", cpu=True)
        with self.assertRaises(FileNotFoundError):
            prepare_detector(args)


class CropAndAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((224, 224, 3), dtype=np.uint8)
        self.image[:, :, 0] = np.arange(224, dtype=np.uint8)[None, :]
        self.image[:, :, 1] = np.arange(224, dtype=np.uint8)[:, None]
        self.template = np.array([
            [38.2946 * 2, 51.6963 * 2],
            [73.5318 * 2, 51.5014 * 2],
            [56.0252 * 2, 71.7366 * 2],
            [41.5493 * 2, 92.3655 * 2],
            [70.7299 * 2, 92.2041 * 2],
        ], dtype=np.float32)

    def _det(self, box, score=0.6):
        return np.array([*box, score, *self.template.ravel()], dtype=np.float32)

    def test_crop_original_slicing_and_clipping(self):
        boxes = np.vstack((self._det((10.9, 20.5, 30.5, 40.5)),
                           self._det((-5, -8, 8, 9))))
        faces = crop_faces(self.image, boxes)
        self.assertEqual([face.shape for face in faces], [(20, 20, 3), (9, 8, 3)])
        np.testing.assert_array_equal(faces[0], self.image[20:40, 10:30])
        self.assertEqual(crop_faces(self.image, np.empty((0, 15))), [])

    def test_crop_rejects_invalid_box_and_image(self):
        for box in ((20, 20, 10, 30), (-20, 0, -10, 10), (10, 10, 10, 20),
                    (300, 0, 310, 10), (10, 10, 10.5, 20)):
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    crop_faces(self.image, self._det(box)[None, :])
        bad = self._det((0, 0, 10, 10))
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            crop_faces(self.image, bad[None, :])
        with self.assertRaises(ValueError):
            crop_faces(np.empty((0, 10, 3)), np.empty((0, 15)))

    def test_alignment_identity_and_original_image_coordinates(self):
        aligned = align_face(self.image, self.template.ravel())
        self.assertEqual(aligned.shape, (224, 224, 3))
        self.assertEqual(aligned.dtype, np.uint8)
        np.testing.assert_array_equal(aligned[20:200, 20:200], self.image[20:200, 20:200])

        # The source points are in full-image coordinates, shifted relative to the template.
        shifted = align_face(self.image, self.template + np.array([5, 7]))
        np.testing.assert_array_equal(shifted[20:200, 20:200], self.image[27:207, 25:205])

    def test_alignment_eligibility_boundaries(self):
        self.assertTrue(is_alignment_candidate(self._det((0, 0, 20, 20), 0.6)))
        self.assertFalse(is_alignment_candidate(self._det((0, 0, 20, 20), 0.599)))
        self.assertFalse(is_alignment_candidate(self._det((0, 0, 19, 20), 0.6)))

    def test_alignment_rejects_invalid_points_and_image(self):
        for points in (np.zeros((4, 2)), np.full((5, 2), np.nan),
                       np.zeros((5, 2)), np.column_stack((np.arange(5), np.arange(5)))):
            with self.subTest(shape=points.shape):
                with self.assertRaises(ValueError):
                    align_face(self.image, points)
        with self.assertRaises(ValueError):
            align_face(np.empty((0, 224, 3)), self.template)


if __name__ == "__main__":
    unittest.main()
