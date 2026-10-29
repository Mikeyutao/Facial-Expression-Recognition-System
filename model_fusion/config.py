"""Shared labels/preprocessing; paths and settings live in cnn4_config.json.

Importing this module does not create directories or load models.
"""
CANONICAL_LABELS = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger']
NUM_CLASSES = len(CANONICAL_LABELS)
FINAL_CANDIDATE = 'stack_mlp/balanced=True'

LABEL_ALIASES = {
    'neutral': 'Neutral', 'happy': 'Happy', 'happiness': 'Happy',
    'sad': 'Sad', 'sadness': 'Sad', 'surprise': 'Surprise', 'surprised': 'Surprise',
    'fear': 'Fear', 'disgust': 'Disgust', 'angry': 'Anger', 'anger': 'Anger',
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def canonicalize_label(name: str) -> str:
    key = str(name).strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f'Unrecognized expression label: {name}')
    return LABEL_ALIASES[key]
