"""Unit and integration-contract coverage for P3-M2 result mapping and rendering."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from demo.combined.backend.multi_face_visualization import (
    _FACE_COLORS_BGR,
    draw_all_faces_with_layout,
    draw_detection_and_expression,
    draw_expression_only,
)
from demo.combined.backend import multi_face_visualization as visualization
from demo.combined.backend.result_mapping import build_visible_face_pairs, render_frame_result


def detection(x1, y1, x2, y2, score=0.95):
    return np.array([x1, y1, x2, y2, score, x1 + 4, y1 + 5, x2 - 4, y1 + 5, (x1 + x2) / 2, (y1 + y2) / 2, x1 + 7, y2 - 5, x2 - 7, y2 - 5], dtype=np.float32)


def frame_result(detections, *, faces=None):
    return {
        "source": "image",
        "frame_index": None,
        "read_count": None,
        "timestamp_ms": None,
        "is_detection_frame": detections is not None,
        "frame_bgr": np.zeros((150, 220, 3), dtype=np.uint8),
        "detections": detections,
        "faces": [] if faces is None else faces,
        "face_errors": [],
    }


class ResultMappingTests(unittest.TestCase):
    def setUp(self):
        self.detections = np.stack((
            detection(5, 10, 38, 48, 0.40),       # not visible
            detection(45, 12, 51, 20, 0.98),       # visible but too small for P2 expression
            detection(75, 20, 125, 80, 0.94),
            detection(135, 35, 195, 105, 0.96),
        ))

    def test_non_contiguous_detection_indexes_preserve_expression_mapping(self):
        expressions = {
            2: {"top_class": "Happy", "confidence": 0.75, "all_scores": {"Happy": 0.75}},
            3: {"top_class": "Sad", "confidence": 0.80, "all_scores": {"Sad": 0.80}},
        }
        pairs, errors = build_visible_face_pairs(frame_result(self.detections), expressions)
        self.assertEqual(errors, [])
        self.assertEqual([int(pair[0][0]) for pair in pairs], [45, 75, 135])
        self.assertIsNone(pairs[0][1])
        self.assertEqual([pair[1]["top_class"] if pair[1] else None for pair in pairs], [None, "Happy", "Sad"])

    def test_m5_face_expression_contract_is_adapted_by_detection_index(self):
        faces = [
            {"detection_index": 3, "expression": {"label": "Anger", "confidence": 0.9, "probabilities": {"Anger": 0.9}}},
            {"detection_index": 2, "expression": {"label": "Happy", "confidence": 0.8, "probabilities": {"Happy": 0.8}}},
        ]
        pairs, errors = build_visible_face_pairs(frame_result(self.detections, faces=faces))
        self.assertEqual(errors, [])
        self.assertEqual([pair[1]["top_class"] if pair[1] else None for pair in pairs], [None, "Happy", "Anger"])

    def test_none_and_empty_detection_semantics_are_not_collapsed_or_cached(self):
        original = np.full((150, 220, 3), 9, dtype=np.uint8)
        for detections in (None, np.empty((0, 15), dtype=np.float32)):
            result = frame_result(detections)
            result["frame_bgr"] = original.copy()
            pairs, errors = build_visible_face_pairs(result)
            self.assertEqual((pairs, errors), ([], []))
            rendered = render_frame_result(result)
            np.testing.assert_array_equal(rendered, original)
            self.assertIsNot(rendered, result["frame_bgr"])

    def test_invalid_bbox_and_expression_are_isolated_without_wrong_label(self):
        rows = np.stack((detection(5, 5, 4, 30), detection(40, 10, 80, 70)))
        pairs, errors = build_visible_face_pairs(frame_result(rows), {1: {"label": "Happy", "confidence": float("nan")}, 9: None})
        self.assertEqual(len(pairs), 1)
        self.assertIsNone(pairs[0][1])
        self.assertEqual({item["detection_index"] for item in errors}, {0, 1, 9})
        with self.assertRaises(ValueError):
            build_visible_face_pairs(frame_result(np.empty((1, 14), dtype=np.float32)))

    def test_nonfinite_detection_row_isolated_without_reindexing_valid_rows(self):
        rows = np.stack((detection(10, 10, 55, 75), detection(70, 10, 115, 75), detection(130, 10, 180, 75)))
        rows[1, 4] = np.nan
        original_rows = rows.copy()
        expressions = {
            0: {"top_class": "Happy", "confidence": 0.8, "all_scores": {}},
            1: {"top_class": "Sad", "confidence": 0.7, "all_scores": {}},
            2: {"top_class": "Anger", "confidence": 0.9, "all_scores": {}},
        }
        result = frame_result(rows)
        pairs, errors = build_visible_face_pairs(result, expressions)
        self.assertEqual([int(pair[0][0]) for pair in pairs], [10, 130])
        self.assertEqual([pair[1]["top_class"] for pair in pairs], ["Happy", "Anger"])
        self.assertEqual(errors, [{"stage": "detection_mapping", "detection_index": 1, "error": "non-finite detection row"}])
        rendered = render_frame_result(result, expressions)
        self.assertEqual(tuple(rendered[40, 10]), _FACE_COLORS_BGR[0])
        self.assertEqual(tuple(rendered[40, 130]), _FACE_COLORS_BGR[1])
        np.testing.assert_equal(rows, original_rows)

    def test_duplicate_and_invalid_face_indexes_are_reported_without_reassignment(self):
        faces = [
            {"detection_index": 2, "expression": {"label": "Happy", "confidence": 0.8, "probabilities": {}}},
            {"detection_index": 2, "expression": {"label": "Sad", "confidence": 0.8, "probabilities": {}}},
            {"detection_index": 9, "expression": {"label": "Anger", "confidence": 0.8, "probabilities": {}}},
            {"detection_index": "1", "expression": None},
        ]
        pairs, errors = build_visible_face_pairs(frame_result(self.detections, faces=faces))
        self.assertEqual([pair[1]["top_class"] if pair[1] else None for pair in pairs], [None, "Happy", None])
        self.assertEqual({item["error"] for item in errors}, {"duplicate detection_index", "invalid detection_index", "detection_index is outside this frame"})


class RendererTests(unittest.TestCase):
    def test_renderer_keeps_source_immutable_and_bgr_output(self):
        detections = np.stack((detection(20, 20, 80, 90), detection(120, 35, 190, 120)))
        result = frame_result(detections)
        original = result["frame_bgr"].copy()
        annotated = render_frame_result(result, {0: {"label": "Happy", "confidence": 0.9, "probabilities": {"Happy": 0.9}}})
        np.testing.assert_array_equal(result["frame_bgr"], original)
        self.assertEqual(annotated.dtype, np.uint8)
        # The upper-left corner is intentionally covered by the score text;
        # sample the unobstructed left edge to check BGR color preservation.
        self.assertEqual(tuple(annotated[60, 20]), _FACE_COLORS_BGR[0])
        self.assertFalse(np.array_equal(annotated, original))
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(rgb[:, :, ::-1], annotated)

    def test_original_compatibility_entrypoints_and_eight_color_cycle(self):
        image = np.zeros((240, 520, 3), dtype=np.uint8)
        pairs = [(detection(10 + index * 52, 80, 46 + index * 52, 150), None) for index in range(9)]
        self.assertIsNone(draw_all_faces_with_layout(image, pairs))
        self.assertEqual(tuple(image[80, 10]), _FACE_COLORS_BGR[0])
        self.assertEqual(tuple(image[80, 10 + 8 * 52]), _FACE_COLORS_BGR[0])
        self.assertIsNone(draw_detection_and_expression(image, pairs[0][0]))
        self.assertIsNone(draw_expression_only(image, pairs[0][0], {"top_class": "Unknown", "confidence": 0.0, "all_scores": {}}))

    def test_unknown_positive_confidence_remains_original_renderer_behavior(self):
        dets = np.stack((detection(50, 50, 140, 130),))
        base = render_frame_result(frame_result(dets), {0: {"top_class": "Unknown", "confidence": 0.0, "all_scores": {}}})
        visible = render_frame_result(frame_result(dets), {0: {"top_class": "Unknown", "confidence": 0.2, "all_scores": {}}})
        self.assertFalse(np.array_equal(base, visible))

    def test_dense_six_face_plans_do_not_cover_detection_confidence_text(self):
        # A compact two-row layout models the real six-face validation grid.
        pairs = [
            (detection(67, 2, 193, 173), {"top_class": "Neutral", "confidence": 0.50, "all_scores": {}}),
            (detection(320, 2, 455, 182), {"top_class": "Happy", "confidence": 0.55, "all_scores": {}}),
            (detection(571, 2, 708, 201), {"top_class": "Fear", "confidence": 0.60, "all_scores": {}}),
            (detection(60, 241, 192, 422), {"top_class": "Sad", "confidence": 0.65, "all_scores": {}}),
            (detection(333, 238, 477, 439), {"top_class": "Disgust", "confidence": 0.70, "all_scores": {}}),
            (detection(576, 247, 712, 445), {"top_class": "Surprise", "confidence": 0.75, "all_scores": {}}),
        ]
        image = np.zeros((506, 775, 3), dtype=np.uint8)
        original = image.copy()
        score_rects = []
        for row, _ in pairs:
            b = list(map(int, row))
            score_rects.append(visualization._score_label_layout(image, "{:.4f}".format(row[4]), b[0], b[1], b[2], b[3], cv2.FONT_HERSHEY_DUPLEX, 0.5, 1, 4)["rect"])
        plans = []
        with patch.object(visualization, "_draw_expression_plan", side_effect=lambda *_args: plans.append(_args[-1])):
            draw_all_faces_with_layout(image, pairs)
        self.assertEqual(len(plans), 6)
        self.assertTrue(all(not visualization._rect_intersects(plan["pill_rect"], score_rect, pad_a=3, pad_b=3) for plan in plans for score_rect in score_rects))
        self.assertFalse(np.array_equal(image, original))
        self.assertEqual(image.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
