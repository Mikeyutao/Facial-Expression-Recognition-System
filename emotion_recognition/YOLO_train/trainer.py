"""Ultralytics classification trainer with class-imbalance handling.

Two options can be combined:

- ``sampler``: draw training batches with ``WeightedRandomSampler`` using
  inverse class-frequency sample weights.
- ``loss``: replace Ultralytics' cross-entropy with one of
  ``losses.LOSS_TYPES``.

Class counts are taken from the training split in the model's class-ID order
(alphabetical folder order), so class weights line up with the YOLO outputs.
"""

import os

import torch
from torch.utils.data import WeightedRandomSampler
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.models.yolo.classify import ClassificationTrainer
from ultralytics.utils.loss import v8ClassificationLoss

from emotion_recognition.YOLO_train.losses import LOSS_TYPES, build_loss, class_counts, sample_weights

DEFAULT_IMBALANCE = {"sampler": False, "loss": "ce", "focal_gamma": 2.0, "label_smoothing": 0.0}


def parse_imbalance(cfg):
    """Validate an ``imbalance`` configuration block and fill in defaults."""
    cfg = dict(cfg or {})
    unknown = set(cfg) - set(DEFAULT_IMBALANCE)
    if unknown:
        raise ValueError(f"Unknown imbalance options: {sorted(unknown)}")
    merged = {**DEFAULT_IMBALANCE, **cfg}
    if merged["loss"] not in LOSS_TYPES:
        raise ValueError(f"Unknown loss {merged['loss']!r}; expected one of {LOSS_TYPES}")
    merged["sampler"] = bool(merged["sampler"])
    merged["focal_gamma"] = float(merged["focal_gamma"])
    merged["label_smoothing"] = float(merged["label_smoothing"])
    return merged


class ImbalanceCriterion:
    """Ultralytics-compatible criterion that wraps a PyTorch classification loss.

    The return format follows ``v8ClassificationLoss`` of the installed
    Ultralytics version (a tensor in 8.3, a dict in 8.4).
    """

    def __init__(self, loss_fn):
        self.loss_fn = loss_fn
        self._reference = v8ClassificationLoss()
        self._dict_items = None

    def __call__(self, preds, batch):
        if self._dict_items is None:
            _, items = self._reference(preds, batch)
            self._dict_items = isinstance(items, dict)

        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        self.loss_fn.to(preds.device)
        loss = self.loss_fn(preds, batch["cls"])
        return loss, ({"loss": loss.detach()} if self._dict_items else loss.detach())


class ImbalanceClassificationTrainer(ClassificationTrainer):
    """``ClassificationTrainer`` with weighted sampling and configurable loss.

    Use ``make_trainer`` to bind an ``imbalance`` configuration.
    """

    imbalance = DEFAULT_IMBALANCE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_pretrain_routine_end", lambda trainer: trainer.install_criterion())
        # Ultralytics may rebuild the criterion, e.g. when resuming.
        self.add_callback("on_train_epoch_start", lambda trainer: trainer.install_criterion())

    def train_targets(self):
        return [sample[1] for sample in self.train_loader.dataset.samples]

    def install_criterion(self):
        if self.imbalance["loss"] == "ce" and self.imbalance["label_smoothing"] == 0:
            return
        model = self.model.module if hasattr(self.model, "module") else self.model
        if isinstance(getattr(model, "criterion", None), ImbalanceCriterion):
            return
        counts = class_counts(self.train_targets(), self.data["nc"])
        loss_fn = build_loss(
            self.imbalance["loss"],
            counts,
            gamma=self.imbalance["focal_gamma"],
            label_smoothing=self.imbalance["label_smoothing"],
        )
        model.criterion = ImbalanceCriterion(loss_fn)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train" or not self.imbalance["sampler"]:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        if rank != -1:
            raise ValueError("Weighted sampling supports single-device training only")

        dataset = self.build_dataset(dataset_path, mode)
        if not dataset.samples:
            raise FileNotFoundError(f"No images found in 'train' split of {dataset_path}")

        targets = [sample[1] for sample in dataset.samples]
        weights = sample_weights(targets, self.data["nc"])
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True
        )
        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=False,
            sampler=sampler,
            num_workers=min(os.cpu_count() or 1, self.args.workers),
            pin_memory=self.device.type == "cuda",
            collate_fn=getattr(dataset, "collate_fn", None),
            drop_last=False,
        )


def make_trainer(imbalance):
    """Return an ``ImbalanceClassificationTrainer`` subclass bound to ``imbalance``."""
    return type("ConfiguredImbalanceTrainer", (ImbalanceClassificationTrainer,), {"imbalance": parse_imbalance(imbalance)})
