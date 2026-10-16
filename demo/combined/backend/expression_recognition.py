"""Five-point alignment extracted from the original combined demo."""

import cv2
import numpy as np


def align_face(img_raw, landmarks, output_size=(224, 224)):
    if not isinstance(img_raw, np.ndarray) or img_raw.ndim != 3 or img_raw.shape[2] != 3 or 0 in img_raw.shape[:2]:
        raise ValueError("img_raw must be a nonempty BGR image")
    source_landmarks = np.asarray(landmarks)
    if source_landmarks.size != 10 or source_landmarks.shape not in ((10,), (5, 2)):
        raise ValueError("landmarks must contain exactly five (x, y) points")
    if not np.isfinite(source_landmarks).all():
        raise ValueError("landmarks must be finite")
    source_landmarks = source_landmarks.reshape(5, 2).astype(np.float32)
    if np.linalg.matrix_rank(np.column_stack((source_landmarks, np.ones(5)))) < 3:
        raise ValueError("landmarks do not define an affine transform")

    standard_landmarks = np.array(
        [
            [38.2946 * 2, 51.6963 * 2],
            [73.5318 * 2, 51.5014 * 2],
            [56.0252 * 2, 71.7366 * 2],
            [41.5493 * 2, 92.3655 * 2],
            [70.7299 * 2, 92.2041 * 2],
        ],
        dtype=np.float32,
    )
    transformation_matrix, _ = cv2.estimateAffine2D(
        source_landmarks,
        standard_landmarks,
        ransacReprojThreshold=np.inf,
    )
    if transformation_matrix is None or not np.isfinite(transformation_matrix).all():
        raise ValueError("could not estimate affine transform from landmarks")
    aligned_face = cv2.warpAffine(img_raw, transformation_matrix, output_size)
    return aligned_face


def is_alignment_candidate(detection, vis_thres=0.6, min_face_side=20):
    """Apply the combined demo's post-detection alignment eligibility checks."""
    b = np.asarray(detection)
    if b.shape != (15,) or not np.isfinite(b).all():
        raise ValueError("detection must be one finite (15,) row")
    if b[4] < vis_thres:
        return False
    fw = float(b[2]) - float(b[0])
    fh = float(b[3]) - float(b[1])
    return min_face_side <= 0 or min(fw, fh) >= min_face_side
