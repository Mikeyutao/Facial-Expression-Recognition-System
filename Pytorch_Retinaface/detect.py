"""Independent bbox cropping from the original RetinaFace detect script."""

import numpy as np


def crop_faces(img_raw, dets, vis_thres=0.6):
    """Crop accepted detection boxes from a BGR image, without padding."""
    if not isinstance(img_raw, np.ndarray) or img_raw.ndim != 3 or img_raw.shape[2] != 3 or 0 in img_raw.shape[:2]:
        raise ValueError("img_raw must be a nonempty BGR image")
    dets = np.asarray(dets)
    if dets.ndim != 2 or dets.shape[1] != 15:
        raise ValueError("dets must have shape (N, 15)")
    cropped_faces = []
    for b in dets:
        if not np.isfinite(b).all():
            raise ValueError("detection contains non-finite values")
        if b[4] < vis_thres:
            continue
        if b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError("detection bbox has reversed or zero-size coordinates")
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img_raw.shape[1], x2)
        y2 = min(img_raw.shape[0], y2)
        if x1 >= x2 or y1 >= y2:
            raise ValueError("detection bbox is empty or outside the image")
        face = img_raw[y1:y2, x1:x2]
        cropped_faces.append(face)
    return cropped_faces
