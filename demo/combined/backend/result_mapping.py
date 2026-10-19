"""P3-M2 adapter from P2 ``FrameResult`` to the original multi-face renderer.

The adapter is intentionally model-free: M5 (or another caller) supplies
expression results keyed by the *current frame's* complete-detection index.
It never treats a compressed list of successful faces as an index-aligned
classification list, and it never caches detections across frames.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from .multi_face_visualization import draw_all_faces_with_layout


ExpressionResult = dict[str, Any]
FacePair = tuple[np.ndarray, ExpressionResult | None]


def _validate_bgr_frame(frame: Any) -> np.ndarray:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.shape[0] or not frame.shape[1]:
        raise ValueError("frame_result['frame_bgr'] must be a nonempty uint8 BGR ndarray with shape (H, W, 3)")
    return frame


def _validate_detections(detections: Any) -> np.ndarray | None:
    if detections is None:
        return None
    array = np.asarray(detections)
    if array.ndim != 2 or array.shape[1:] != (15,) or not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError("frame_result['detections'] must be None or a real numeric array with shape (N, 15)")
    return array


def _normalise_expression(value: Any) -> ExpressionResult | None:
    """Accept the original or current M5 expression dictionary without guessing labels."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("expression result must be a mapping or None")
    top_class = value.get("top_class", value.get("label"))
    confidence = value.get("confidence")
    scores = value.get("all_scores", value.get("probabilities", {}))
    if not isinstance(top_class, str) or not top_class:
        raise ValueError("expression result requires a nonempty top_class or label")
    if isinstance(confidence, bool):
        raise ValueError("expression confidence must be a finite number in [0, 1]")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("expression confidence must be a finite number in [0, 1]") from exc
    if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("expression confidence must be a finite number in [0, 1]")
    if not isinstance(scores, Mapping):
        raise ValueError("expression all_scores or probabilities must be a mapping")
    copied_scores: dict[str, float] = {}
    for label, score in scores.items():
        if not isinstance(label, str):
            raise ValueError("expression score labels must be strings")
        try:
            number = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError("expression scores must be finite numbers") from exc
        if not np.isfinite(number):
            raise ValueError("expression scores must be finite numbers")
        copied_scores[label] = number
    return {"top_class": top_class, "confidence": confidence, "all_scores": copied_scores}


def _expressions_from_faces(frame_result: Mapping[str, Any], errors: list[dict[str, Any]]) -> dict[int, Any]:
    by_index: dict[int, Any] = {}
    for position, face in enumerate(frame_result.get("faces", []) or []):
        if not isinstance(face, Mapping):
            errors.append({"stage": "expression_mapping", "face_position": position, "error": "face must be a mapping"})
            continue
        index = face.get("detection_index")
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
            errors.append({"stage": "expression_mapping", "face_position": position, "error": "invalid detection_index"})
            continue
        if int(index) in by_index:
            errors.append({"stage": "expression_mapping", "detection_index": int(index), "error": "duplicate detection_index"})
            continue
        by_index[int(index)] = face.get("expression")
    return by_index


def build_visible_face_pairs(frame_result: Mapping[str, Any], expression_results_by_index: Mapping[int, Any] | None = None, *, vis_thres: float = 0.6) -> tuple[list[FacePair], list[dict[str, Any]]]:
    """Return original-renderer pairs and non-fatal per-face mapping errors.

    ``detections is None`` means detection did not run and returns an empty
    pair list.  An empty ``(0, 15)`` array means detection ran with no faces;
    it also returns no pairs, while preserving that distinction in FrameResult.
    """
    if isinstance(vis_thres, bool):
        raise ValueError("vis_thres must be a finite number")
    try:
        vis_thres = float(vis_thres)
    except (TypeError, ValueError) as exc:
        raise ValueError("vis_thres must be a finite number") from exc
    if not np.isfinite(vis_thres):
        raise ValueError("vis_thres must be a finite number")
    detections = _validate_detections(frame_result.get("detections"))
    errors: list[dict[str, Any]] = []
    if detections is None or not len(detections):
        return [], errors
    if expression_results_by_index is not None and not isinstance(expression_results_by_index, Mapping):
        raise ValueError("expression_results_by_index must be a mapping keyed by detection_index")
    if expression_results_by_index is None:
        by_index = _expressions_from_faces(frame_result, errors)
    else:
        by_index = {}
        for raw_index, expression in expression_results_by_index.items():
            if isinstance(raw_index, bool) or not isinstance(raw_index, (int, np.integer)) or raw_index < 0 or raw_index >= len(detections):
                errors.append({"stage": "expression_mapping", "detection_index": raw_index, "error": "invalid detection_index"})
                continue
            by_index[int(raw_index)] = expression
    for detection_index in tuple(by_index):
        if detection_index >= len(detections):
            errors.append({"stage": "expression_mapping", "detection_index": detection_index, "error": "detection_index is outside this frame"})
            del by_index[detection_index]
    pairs: list[FacePair] = []
    for detection_index, row in enumerate(detections):
        if not np.isfinite(row).all():
            errors.append({"stage": "detection_mapping", "detection_index": detection_index, "error": "non-finite detection row"})
            continue
        if float(row[4]) < vis_thres:
            continue
        if row[2] <= row[0] or row[3] <= row[1]:
            errors.append({"stage": "detection_mapping", "detection_index": detection_index, "error": "non-positive bbox extent"})
            continue
        raw_expression = by_index.get(detection_index)
        try:
            expression = _normalise_expression(raw_expression)
        except ValueError as exc:
            errors.append({"stage": "expression_mapping", "detection_index": detection_index, "error": str(exc)})
            expression = None
        pairs.append((row.copy(), expression))
    return pairs, errors


def render_frame_result(frame_result: Mapping[str, Any], expression_results_by_index: Mapping[int, Any] | None = None, *, vis_thres: float = 0.6) -> np.ndarray:
    """Return a newly allocated annotated BGR frame without changing FrameResult.

    Call ``build_visible_face_pairs`` directly when its per-face mapping
    errors need to be reported to a caller; this renderer deliberately keeps
    its ndarray-only return contract.

    M5/Gradio conversion belongs at the UI boundary, e.g.:
    ``rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)``.
    """
    annotated = _validate_bgr_frame(frame_result.get("frame_bgr")).copy()
    pairs, _ = build_visible_face_pairs(frame_result, expression_results_by_index, vis_thres=vis_thres)
    draw_all_faces_with_layout(annotated, pairs)
    return annotated
