"""Label convention helpers for the YOLO classification branch.

Ultralytics assigns class IDs to ImageFolder directories in alphabetical
order, so a YOLO model trained on ``Anger/ Disgust/ ... Surprise/`` outputs
probabilities in that order. The project interface defined in
``daaset/data_readme.md`` uses a different, fixed order. The helpers in this
module translate dataset folder names and YOLO outputs into the project order.
"""

import numpy as np

# Unified seven-class order shared by every training and inference component.
CLASS_NAMES = ("Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Folder names used by the source datasets, keyed in lower case.
LABEL_ALIASES = {
    "neutral": "Neutral",
    "happy": "Happy",
    "happiness": "Happy",
    "sad": "Sad",
    "sadness": "Sad",
    "surprise": "Surprise",
    "surprised": "Surprise",
    "fear": "Fear",
    "disgust": "Disgust",
    "anger": "Anger",
    "angry": "Anger",
}


def canonical_label(name):
    """Return the project label for a dataset folder name.

    Raises ``ValueError`` for labels outside the seven-class task, such as
    AffectNet's ``Contempt``.
    """
    key = str(name).strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unsupported expression label: {name!r}")
    return LABEL_ALIASES[key]


def yolo_to_project_index(yolo_names):
    """Map YOLO class IDs to project class IDs.

    ``yolo_names`` is the ``model.names`` attribute of an Ultralytics model,
    either a ``{id: name}`` dict or a list of names in ID order. The returned
    list ``mapping`` satisfies ``mapping[yolo_id] == project_id``.
    """
    if isinstance(yolo_names, dict):
        names = [yolo_names[idx] for idx in sorted(yolo_names)]
    else:
        names = list(yolo_names)

    mapping = [CLASS_TO_ID[canonical_label(name)] for name in names]
    if sorted(mapping) != list(range(NUM_CLASSES)):
        raise ValueError(
            f"YOLO classes {names} do not cover the seven project labels exactly once"
        )
    return mapping


def reorder_probs(probs, yolo_names):
    """Reorder YOLO class probabilities into the project class order.

    ``probs`` has shape ``(7,)`` or ``(N, 7)`` with columns in YOLO order.
    The result has the same shape with columns in ``CLASS_NAMES`` order.
    """
    probs = np.asarray(probs)
    if probs.shape[-1] != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} class scores, got shape {probs.shape}")

    mapping = yolo_to_project_index(yolo_names)
    reordered = np.empty_like(probs)
    reordered[..., mapping] = probs
    return reordered
