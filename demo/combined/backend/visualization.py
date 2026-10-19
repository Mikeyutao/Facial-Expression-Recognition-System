"""OpenCV overlays for backend inference results (no UI dependency)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def annotate_frame(frame_result: dict[str, Any]) -> np.ndarray:
    """Return a new BGR frame annotated with detections and expressions."""
    frame = np.asarray(frame_result["frame_bgr"])
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("frame_result must contain a uint8 BGR frame")
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    for face in frame_result.get("faces", []):
        bbox = np.asarray(face["bbox"], dtype=np.float64)
        if bbox.shape != (4,) or not np.isfinite(bbox).all():
            continue
        x1 = int(np.clip(round(bbox[0]), 0, max(width - 1, 0)))
        y1 = int(np.clip(round(bbox[1]), 0, max(height - 1, 0)))
        x2 = int(np.clip(round(bbox[2]), 0, max(width - 1, 0)))
        y2 = int(np.clip(round(bbox[3]), 0, max(height - 1, 0)))
        if x2 <= x1 or y2 <= y1:
            continue

        expression = face.get("expression")
        color = (39, 196, 84) if expression is not None else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        detection_score = float(face.get("score", 0.0))
        if expression is None:
            text = f"face {detection_score:.2f}"
        else:
            text = f"{expression['label']} {expression['confidence']:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        text_top = max(0, y1 - text_height - baseline - 6)
        cv2.rectangle(
            annotated,
            (x1, text_top),
            (min(width - 1, x1 + text_width + 8), y1),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 4, max(text_height, y1 - baseline - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        landmarks = np.asarray(face.get("landmarks", []), dtype=np.float64)
        if landmarks.size == 10 and np.isfinite(landmarks).all():
            for point_x, point_y in landmarks.reshape(5, 2):
                px = int(np.clip(round(point_x), 0, max(width - 1, 0)))
                py = int(np.clip(round(point_y), 0, max(height - 1, 0)))
                cv2.circle(annotated, (px, py), 1, (255, 180, 0), 2)
    return annotated
