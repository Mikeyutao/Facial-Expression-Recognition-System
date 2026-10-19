from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from demo.combined.backend import pipeline


def make_detection(score=0.9, box=(20, 30, 140, 180)):
    row = np.zeros(15, dtype=np.float32)
    row[:5] = (*box, score)
    row[5:] = [60, 70, 100, 70, 80, 100, 65, 135, 95, 135]
    return row


class FakeCapture:
    def __init__(self, reads, *, opened=True, fps=29.97, width=64, height=48, frame_count=None, timestamps=None):
        self.reads = list(reads)
        self.opened = opened
        self.fps = fps
        self.width = width
        self.height = height
        self.frame_count = len(reads) if frame_count is None else frame_count
        self.timestamps = list(timestamps or [])
        self.released = False
        self.set_calls = []

    def isOpened(self):
        return self.opened

    def read(self):
        return self.reads.pop(0) if self.reads else (False, None)

    def release(self):
        self.released = True

    def set(self, key, value):
        self.set_calls.append((key, value))
        return True

    def get(self, property_id):
        values = {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_WIDTH: self.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
            cv2.CAP_PROP_POS_MSEC: self.timestamps.pop(0) if self.timestamps else 0.0,
        }
        return values[property_id]


class MediaPipelineTests(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(frame_interval=2, vis_thres=0.6, min_face_side_expression=20, camera_id=0)
        self.frame = np.full((224, 224, 3), 17, dtype=np.uint8)
        self.valid_detections = np.stack((
            make_detection(0.4),
            make_detection(0.95),
            make_detection(0.99, (1, 1, 10, 10)),
        ))

    def _fake_detector(self, seen, result=None):
        detections = self.valid_detections if result is None else result

        def detect(_net, _cfg, _device, image, _args, print_timing=False):
            self.assertFalse(print_timing)
            seen.append(image.copy())
            return detections.copy()

        return detect

    def test_image_array_priority_rgb_conversion_and_no_input_mutation(self):
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        original = rgb.copy()
        seen = []
        with patch.object(pipeline, "detect_faces", self._fake_detector(seen)), \
             patch.object(pipeline, "crop_faces", return_value=[np.zeros((4, 4, 3), dtype=np.uint8)]), \
             patch.object(pipeline, "align_face", return_value=np.zeros((224, 224, 3), dtype=np.uint8)):
            result = pipeline.process_image_input(
                None, {}, None, self.args, image_path="does-not-matter.png", image_numpy=rgb,
                input_color="rgb",
            )
        np.testing.assert_array_equal(rgb, original)
        self.assertTrue(np.all(seen[0][:, :, 2] == 255))
        self.assertEqual(result["source"], "image")
        self.assertEqual(result["detections"].shape, (3, 15))
        self.assertEqual([face["detection_index"] for face in result["faces"]], [1])
        self.assertEqual(result["faces"][0]["cropped_bgr"].shape, (4, 4, 3))
        self.assertEqual(result["faces"][0]["aligned_bgr"].shape, (224, 224, 3))

    def test_path_loading_and_invalid_image_inputs(self):
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "frame.png"
            self.assertTrue(cv2.imwrite(str(image_path), self.frame))
            with patch.object(pipeline, "detect_faces", self._fake_detector(seen, np.empty((0, 15), dtype=np.float32))):
                result = pipeline.process_image_input(None, {}, None, self.args, image_path=image_path)
            self.assertEqual(result["detections"].shape, (0, 15))
            self.assertEqual(result["faces"], [])
        with self.assertRaises(FileNotFoundError):
            pipeline.process_image_input(None, {}, None, self.args, image_path="missing.png")
        for invalid in (None, np.empty((0, 3, 3), dtype=np.uint8), np.zeros((4, 4), dtype=np.uint8),
                        np.zeros((4, 4, 4), dtype=np.uint8), np.zeros((4, 4, 3), dtype=np.float32)):
            with self.subTest(shape=getattr(invalid, "shape", None)):
                with self.assertRaises(ValueError):
                    pipeline.process_image_input(None, {}, None, self.args, image_numpy=invalid)
        with self.assertRaises(ValueError):
            pipeline.process_image_input(None, {}, None, self.args, image_numpy=self.frame, input_color="auto")

    def test_alignment_uses_full_frame_landmarks_and_face_errors_are_isolated(self):
        seen_landmarks = []

        def align(image, landmarks):
            self.assertEqual(image.shape, self.frame.shape)
            seen_landmarks.append(landmarks.copy())
            return np.zeros((224, 224, 3), dtype=np.uint8)

        with patch.object(pipeline, "detect_faces", self._fake_detector([], self.valid_detections[1:2])), \
             patch.object(pipeline, "crop_faces", side_effect=ValueError("outside frame")), \
             patch.object(pipeline, "align_face", side_effect=align):
            result = pipeline.process_frame_bgr(None, {}, None, self.args, self.frame, source="image")
        self.assertEqual(result["faces"][0]["detection_index"], 0)
        self.assertIsNone(result["faces"][0]["cropped_bgr"])
        np.testing.assert_array_equal(seen_landmarks[0], self.valid_detections[1, 5:])
        self.assertEqual(result["face_errors"][0]["stage"], "crop")

    def test_detection_contract_rejects_wrong_shape_dtype_and_nonfinite(self):
        bad_values = [np.empty((0, 14), dtype=np.float32), np.empty((0, 15), dtype=np.float64),
                      np.full((1, 15), np.nan, dtype=np.float32)]
        for bad in bad_values:
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                with patch.object(pipeline, "detect_faces", self._fake_detector([], bad)):
                    with self.assertRaises(ValueError):
                        pipeline.process_frame_bgr(None, {}, None, self.args, self.frame, source="image")

    def test_video_sampling_counts_metadata_and_release(self):
        frames = [(True, np.full((48, 64, 3), index, dtype=np.uint8)) for index in range(25)]
        capture = FakeCapture(frames, timestamps=[index * 33.37 for index in range(25)])
        seen = []
        progress = []
        with tempfile.NamedTemporaryFile(suffix=".avi") as video_file, \
             patch.object(pipeline, "detect_faces", self._fake_detector(seen, np.empty((0, 15), dtype=np.float32))):
            results = list(pipeline.iter_video_frames(
                None, {}, None, self.args, video_file.name,
                capture_factory=lambda _path: capture,
                progress_callback=lambda current, total: progress.append((current, total)),
            ))
        self.assertTrue(capture.released)
        self.assertEqual(len(results), 25)
        self.assertEqual([item["read_count"] for item in results], list(range(1, 26)))
        self.assertEqual([item["read_count"] for item in results if item["is_detection_frame"]], list(range(2, 26, 2)))
        self.assertEqual(len(seen), 12)
        self.assertIsNone(results[0]["detections"])
        self.assertEqual(results[1]["detections"].shape, (0, 15))
        self.assertEqual(results[0]["media_fps"], 29.97)
        self.assertEqual(progress[-1], (25, 25))

    def test_video_interval_stop_invalid_metadata_and_cleanup_on_detector_error(self):
        for interval in (True, 0, -1, 1.5):
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    list(pipeline.iter_video_frames(None, {}, None, self.args, "unused", frame_interval=interval))
        capture = FakeCapture([(True, self.frame)], fps=float("nan"), width=0, height=-1, frame_count=0)
        with tempfile.NamedTemporaryFile(suffix=".avi") as video_file, \
             patch.object(pipeline, "detect_faces", side_effect=RuntimeError("detector failed")):
            iterator = pipeline.iter_video_frames(None, {}, None, self.args, video_file.name, frame_interval=1,
                                                  capture_factory=lambda _path: capture)
            with self.assertRaisesRegex(RuntimeError, "detector failed"):
                next(iterator)
        self.assertTrue(capture.released)

        stopped_capture = FakeCapture([(True, self.frame)])
        with tempfile.NamedTemporaryFile(suffix=".avi") as video_file:
            results = list(pipeline.iter_video_frames(None, {}, None, self.args, video_file.name,
                                                      capture_factory=lambda _path: stopped_capture,
                                                      stop_callback=lambda: True))
        self.assertEqual(results, [])
        self.assertTrue(stopped_capture.released)

    def test_open_camera_fallback_and_warmup_consumption(self):
        unusable = FakeCapture([], opened=False)
        usable = FakeCapture([(False, None), (True, self.frame), (True, self.frame)])
        calls = []

        def factory(identifier, backend):
            calls.append((identifier, backend))
            return unusable if len(calls) == 1 else usable

        capture = pipeline._open_camera_capture(7, warmup_reads=2, capture_factory=factory)
        self.assertIs(capture, usable)
        self.assertTrue(unusable.released)
        self.assertTrue(usable.set_calls)
        self.assertEqual(len(usable.reads), 1)  # Warmup consumed the readable frame.
        capture.release()

    def test_webcam_sampling_reconnect_and_generator_close_release(self):
        first = FakeCapture([(True, self.frame), (True, self.frame), (True, self.frame), (True, self.frame)])
        seen = []
        with patch.object(pipeline, "detect_faces", self._fake_detector(seen, np.empty((0, 15), dtype=np.float32))):
            iterator = pipeline.iter_webcam_frames(
                None, {}, None, self.args, warmup_reads=1, failure_sleep_seconds=0,
                open_capture=lambda _identifier, _warmup: first,
            )
            first_result = next(iterator)
            self.assertEqual(first_result["read_count"], 1)
            self.assertFalse(first_result["is_detection_frame"])
            iterator.close()
        self.assertTrue(first.released)

        failed = FakeCapture([(False, None), (False, None)])
        reconnected = FakeCapture([(True, self.frame), (True, self.frame), (True, self.frame)])
        openings = iter((failed, reconnected))
        with patch.object(pipeline, "detect_faces", self._fake_detector([], np.empty((0, 15), dtype=np.float32))):
            iterator = pipeline.iter_webcam_frames(
                None, {}, None, self.args, warmup_reads=1, max_consecutive_failures=2,
                max_reconnects=1, failure_sleep_seconds=0,
                open_capture=lambda _identifier, _warmup: next(openings),
            )
            result = next(iterator)
            self.assertEqual(result["read_count"], 1)
            self.assertFalse(result["is_detection_frame"])
            result = next(iterator)
            self.assertEqual(result["read_count"], 2)
            self.assertTrue(result["is_detection_frame"])
            iterator.close()
        self.assertTrue(failed.released)
        self.assertTrue(reconnected.released)

    def test_webcam_reconnect_limit_and_stop_flag(self):
        failed = FakeCapture([(False, None), (False, None), (False, None), (False, None)])
        with self.assertRaisesRegex(OSError, "reconnect limit"):
            iterator = pipeline.iter_webcam_frames(
                None, {}, None, self.args, warmup_reads=1, max_consecutive_failures=1,
                max_reconnects=0, failure_sleep_seconds=0,
                open_capture=lambda _identifier, _warmup: failed,
            )
            next(iterator)
        self.assertTrue(failed.released)

        stopped = FakeCapture([(True, self.frame)])
        results = list(pipeline.iter_webcam_frames(
            None, {}, None, self.args, stop_flag=[True], warmup_reads=1, failure_sleep_seconds=0,
            open_capture=lambda _identifier, _warmup: stopped,
        ))
        self.assertEqual(results, [])
        self.assertTrue(stopped.released)


if __name__ == "__main__":
    unittest.main()
