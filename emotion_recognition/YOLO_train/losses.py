"""Class-imbalance losses for YOLO classification training.

``FocalLoss`` and the inverse-frequency class weights follow the definitions
used by the CNN branch (``emotion_recognition/backbone_train/train_2.py``) so
that both model families are trained with the same objective.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOSS_TYPES = ("ce", "weighted_ce", "focal", "focal_weighted")


def class_counts(targets, num_classes):
    """Count samples per class ID."""
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
    if len(counts) != num_classes:
        raise ValueError(f"Targets contain class IDs outside 0..{num_classes - 1}")
    return counts


def inverse_frequency_weights(counts):
    """Return inverse-frequency class weights normalized to a mean of 1."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 1 or (counts <= 0).any():
        raise ValueError(f"Every class needs at least one training sample, got counts {counts.tolist()}")
    weights = 1.0 / counts
    return weights / weights.mean()


def sample_weights(targets, num_classes):
    """Per-sample weights for ``WeightedRandomSampler`` (inverse class frequency)."""
    targets = np.asarray(targets, dtype=np.int64)
    weights = 1.0 / class_counts(targets, num_classes).astype(np.float64)
    return weights[targets]


class FocalLoss(nn.Module):
    """Focal loss with optional class weights and label smoothing."""

    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", None if weight is None else torch.as_tensor(weight, dtype=torch.float32))

    def forward(self, inputs, targets):
        probs = F.softmax(inputs, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - pt) ** self.gamma

        if self.label_smoothing > 0:
            n_classes = inputs.size(1)
            one_hot = torch.zeros_like(inputs).scatter(1, targets.unsqueeze(1), 1)
            smooth = one_hot * (1 - self.label_smoothing) + (1 - one_hot) * self.label_smoothing / (n_classes - 1)
            ce_loss = -(smooth * F.log_softmax(inputs, dim=1)).sum(dim=1)
            if self.weight is not None:
                focal_weight = focal_weight * self.weight.gather(0, targets)
        else:
            ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction="none")

        return (focal_weight * ce_loss).mean()


def build_loss(loss_type, counts=None, gamma=2.0, label_smoothing=0.0):
    """Create the training loss for one of ``LOSS_TYPES``.

    ``counts`` are the training class counts in the model's class-ID order and
    are required for the weighted variants.
    """
    if loss_type not in LOSS_TYPES:
        raise ValueError(f"Unknown loss {loss_type!r}; expected one of {LOSS_TYPES}")

    weight = None
    if loss_type in ("weighted_ce", "focal_weighted"):
        if counts is None:
            raise ValueError(f"{loss_type} requires training class counts")
        weight = torch.as_tensor(inverse_frequency_weights(counts), dtype=torch.float32)

    if loss_type in ("ce", "weighted_ce"):
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    return FocalLoss(gamma=gamma, weight=weight, label_smoothing=label_smoothing)
