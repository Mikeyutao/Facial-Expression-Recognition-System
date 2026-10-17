#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Domain Adversarial Training (DANN) 训练脚本。
基于 train_4.py 的结构与风格，增加 Domain Classifier + GRL，双域数据路径与域对抗损失。
"""

import warnings
warnings.filterwarnings("ignore")
import os
import sys
import argparse
from datetime import datetime
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["ALBUMENTATIONS_DISABLE_VERSION_CHECK"] = "1"
os.environ["ALBUMENTATIONS_DISABLE_NETWORK"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import timm
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from preprocess import AffectNetDataset
import numpy as np
import matplotlib.pyplot as plt
import time
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
import seaborn as sns
import random
import torch.nn.functional as F

IMAGE_SIZE = 224

# 数据增强：源域较强（与 train_4.py 一致）；目标域较弱，减轻域对齐时的额外分布扰动
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
    A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.5),
    A.Rotate(limit=15, p=0.4),
    A.GaussNoise(var_limit=(5, 25), p=0.3),
    A.CoarseDropout(max_holes=6, max_height=24, max_width=24, fill_value=0, p=0.3),
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

train_transform_target = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.35),
    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=8, p=0.35),
    A.Rotate(limit=8, p=0.25),
    A.GaussNoise(var_limit=(3, 12), p=0.15),
    A.CoarseDropout(max_holes=2, max_height=16, max_width=16, fill_value=0, p=0.15),
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


class EMA:
    """指数移动平均，用于稳定模型权重"""
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


class FocalLoss(nn.Module):
    """Focal Loss（与 train_4.py 一致）"""
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        if self.label_smoothing > 0:
            n_classes = inputs.size(1)
            one_hot = torch.zeros_like(inputs).scatter(1, targets.unsqueeze(1), 1)
            smooth_labels = one_hot * (1 - self.label_smoothing) + (1 - one_hot) * self.label_smoothing / (n_classes - 1)

            probs = F.softmax(inputs, dim=1)

            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            focal_weight = (1 - pt) ** self.gamma

            log_probs = F.log_softmax(inputs, dim=1)
            ce_loss = -(smooth_labels * log_probs).sum(dim=1)

            if self.weight is not None:
                class_weight_tensor = self.weight.gather(0, targets)
                focal_weight = focal_weight * class_weight_tensor

            focal_loss = focal_weight * ce_loss
            return focal_loss.mean()
        else:
            probs = F.softmax(inputs, dim=1)

            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

            focal_weight = (1 - pt) ** self.gamma

            ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')

            focal_loss = focal_weight * ce_loss

            return focal_loss.mean()


# ==================== 路径与训练超参====================
SOURCE_DATA_DIR = '/data/yutao1.sun/code/facial-reco/facial-data/AffectNet/AffectNet_2026/train'
TARGET_DATA_DIR = '/data/yutao1.sun/code/facial-reco/facial-data/emotion-domestic/train'
SOURCE_VAL_DIR = '/data/yutao1.sun/code/facial-reco/facial-data/AffectNet/AffectNet_2026/val'
TARGET_VAL_DIR = '/data/yutao1.sun/code/facial-reco/facial-data/emotion-domestic/val'
NUM_CLASSES = 7
MODEL_NAME = "tf_efficientnetv2_s"

EMOTION_LABELS = {
        'Neutral': 0,
        'Happy': 1,
        'Sad': 2,
        'Surprise': 3,
        'Fear': 4,
        'Disgust': 5,
        'Anger': 6,
        #'Contempt': 7
        } 

BATCH_SIZE_PER_GPU = 64
EPOCHS = 150
BASE_LR = 3e-4

WARMUP_EPOCHS = 10
WARMUP_LR = 1e-6

PATIENCE = 20
# 早停与 best_model 均基于 Val Src Acc 与 Val Tgt Acc 的调和平均；MIN_DELTA 为该指标上的最小提升（百分点）
MIN_DELTA = 0.001

DROP_RATE = 0.2
WEIGHT_DECAY = 5e-4

OPTIMIZER_TYPE = "AdamW"
MOMENTUM = 0.9

USE_MIXUP_CUTMIX = True
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 0.2

LOSS_FUNCTION_TYPE = "CrossEntropy"
FOCAL_GAMMA = 2.0

USE_EMA = True
EMA_DECAY = 0.999

SAVE_EACH_5 = False

SCHEDULER_TYPE = "CosineAnnealingWarmRestarts"
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5

LABEL_SMOOTHING = 0.05
T_0 = 30
T_MULT = 2
ETA_MIN = 1e-7
T_MAX = 60

# DANN
LAMBDA_DOMAIN = 1.0
DOMAIN_LAMBDA_RAMP_EPOCHS = 0
DOMAIN_CLASSIFIER_HIDDEN = 256

GPU_LIST = ["1"]
SHOW_DATALOADER_INFO = False

os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(GPU_LIST)


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)


class DomainClassifier(nn.Module):
    """两层 MLP + ReLU，输出 source/target 二分类 logits"""
    def __init__(self, in_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


class DANNModel(nn.Module):
    """
    backbone + classifier 与 timm 一致；在 pooled feature 上分支：
    classifier(feature)；domain_classifier(GRL(feature))
    """
    def __init__(self, timm_model: nn.Module, domain_hidden: int = 256):
        super().__init__()
        self.backbone = timm_model
        feat_dim = timm_model.num_features
        self.grl = GradientReversalLayer(alpha=1.0)
        self.domain_classifier = DomainClassifier(feat_dim, hidden_dim=domain_hidden)

    def set_grl_alpha(self, alpha: float):
        self.grl.alpha = float(alpha)

    def forward(self, x):
        feat = self.backbone.forward_features(x)
        feat = self.backbone.forward_head(feat, pre_logits=True)
        cls_logits = self.backbone.get_classifier()(feat)
        rev = self.grl(feat)
        domain_logits = self.domain_classifier(rev)
        return cls_logits, domain_logits


def model_cls_logits_only(out):
    if isinstance(out, tuple):
        return out[0]
    return out


def show_paramater():
    print("--" * 20)
    print("参数配置：")
    print(f"脚本名称：domain_adaption.py")
    print(f"IMG_SIZE(训练图像大小): {IMAGE_SIZE}")
    print(f"MODEL_NAME(模型 backbone 名称): {MODEL_NAME}")
    print(f"NUM_CLASSES(类别数): {NUM_CLASSES}")
    print(f"SOURCE_DATA_DIR(源域训练路径): {SOURCE_DATA_DIR}")
    print(f"TARGET_DATA_DIR(目标域训练路径): {TARGET_DATA_DIR}")
    print(f"SOURCE_VAL_DIR(源域验证路径): {SOURCE_VAL_DIR}")
    print(f"TARGET_VAL_DIR(目标域验证路径): {TARGET_VAL_DIR}")
    print(f"LAMBDA_DOMAIN(域对抗损失权重): {LAMBDA_DOMAIN}")
    print(f"DOMAIN_LAMBDA_RAMP_EPOCHS(域损失线性预热 epoch 数，0 表示常数): {DOMAIN_LAMBDA_RAMP_EPOCHS}")
    print(f"DOMAIN_CLASSIFIER_HIDDEN(域分类器隐藏层维度): {DOMAIN_CLASSIFIER_HIDDEN}")
    print(f"BATCH_SIZE_PER_GPU(每个 GPU 的 batch size): {BATCH_SIZE_PER_GPU}")
    print(f"EPOCHS(训练批次): {EPOCHS}")
    print(f"BASE_LR(基础学习率): {BASE_LR}")
    print(f"WARMUP_EPOCHS(预热训练批次): {WARMUP_EPOCHS}")
    print(f"WARMUP_LR(预热学习率): {WARMUP_LR}")
    print(f"DROP_RATE(丢弃率): {DROP_RATE}")
    print(f"WEIGHT_DECAY(权重衰减): {WEIGHT_DECAY}")
    print(f"PATIENCE(早停容忍度，按 Val 调和平均无提升计): {PATIENCE}")
    print(f"MIN_DELTA(Val Src/Tgt 调和平均上的最小提升，百分点): {MIN_DELTA}")
    print(f"LOSS_FUNCTION_TYPE(损失函数类型): {LOSS_FUNCTION_TYPE}")
    if LOSS_FUNCTION_TYPE == "FocalLoss":
        print(f"FOCAL_GAMMA(Focal Loss 的 gamma 参数): {FOCAL_GAMMA}")
    print(f"USE_MIXUP_CUTMIX(使用 Mixup/CutMix，仅作用于源域 batch): {USE_MIXUP_CUTMIX}")
    if USE_MIXUP_CUTMIX:
        print(f"MIXUP_ALPHA(Mixup 参数): {MIXUP_ALPHA}")
        print(f"CUTMIX_ALPHA(CutMix 参数): {CUTMIX_ALPHA}")
    print(f"USE_EMA(使用 EMA): {USE_EMA}")
    if USE_EMA:
        print(f"EMA_DECAY(EMA 衰减率): {EMA_DECAY}")
    print(f"SAVE_EACH_5(每 5 个 epoch 保存模型): {SAVE_EACH_5}")
    print(f"OPTIMIZER_TYPE(优化器类型): {OPTIMIZER_TYPE}")
    if OPTIMIZER_TYPE == "SGD":
        print(f"MOMENTUM(SGD 动量参数): {MOMENTUM}")
    print(f"SCHEDULER_TYPE(学习率调度器类型): {SCHEDULER_TYPE}")
    if SCHEDULER_TYPE == "ReduceLROnPlateau":
        print(f"SCHEDULER_PATIENCE(学习率调整容忍度): {SCHEDULER_PATIENCE}")
        print(f"SCHEDULER_FACTOR(学习率调整因子): {SCHEDULER_FACTOR}")
    if SCHEDULER_TYPE == "CosineAnnealingWarmRestarts":
        print(f'T_0(初始学习率周期): {T_0}')
        print(f'T_MULT(学习率周期倍增因子): {T_MULT}')
    if SCHEDULER_TYPE == "CosineAnnealingLR":
        print(f'T_MAX(最大学习率周期): {T_MAX}')
    print(f"LABEL_SMOOTHING(标签平滑参数): {LABEL_SMOOTHING}")
    print(f'ETA_MIN(最小学习率): {ETA_MIN}')
    print(f"USING_GPU(使用的 GPU 列表): {GPU_LIST}")
    print("\n数据增强 — 源域训练 train_transform（较强，与 train_4 风格一致）：")
    print(train_transform)
    print("\n数据增强 — 目标域训练 train_transform_target（较弱）：")
    print(train_transform_target)
    print("\n数据增强 — 验证集 val_transform（源/目标验证共用）：")
    print(val_transform)
    print("--" * 20)


timestamp = time.strftime("%Y%m%d-%H%M%S")
checkpoint_dir = f"runs/{timestamp}/models"
log_dir = f"runs/{timestamp}"
log_path = os.path.join(log_dir, f"{timestamp}.log")
tb_log_dir = f"runs/{timestamp}"


class Logger(object):
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, "a", encoding="utf-8")
        self.buffer = ""

    def write(self, message):
        self.terminal.write(message)
        if "Rank0 Epoch" in message and "%" in message and "[" in message and "]" in message:
            self.buffer = message
        elif "Epoch" in message and ("Train Loss" in message or "Val Loss" in message or "[Train]" in message or "Val]" in message):
            if self.buffer:
                self.log.write(self.buffer + "\n")
                self.buffer = ""
            self.log.write(message)
        else:
            self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def visualize_samples(dataset, num_samples=8, split="source"):
    """split: 用于输出文件名，如 train_example_source.png / train_example_target.png。"""
    emotion_labels = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger']

    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        img_np = image.permute(1, 2, 0).cpu().numpy()
        img_np = img_np * std + mean
        img_np = np.clip(img_np, 0, 1)
        img_np = (img_np * 255).astype(np.uint8)

        axes[i].imshow(img_np)
        axes[i].set_title(f'Label: {emotion_labels[label]}')
        axes[i].axis('off')

    fig.suptitle(f'Train samples ({split})', fontsize=14, y=1.02)
    plt.tight_layout()
    out_name = f"train_example_{split}.png"
    plt.savefig(f'{tb_log_dir}/{out_name}', bbox_inches='tight')
    plt.close()
    print(f"Sample images saved to {out_name}")


def eval_and_visualize(model, val_loader, checkpoint_dir, epoch=None, use_ema=None, ema=None, tag=""):
    print("\nPerforming evaluation and visualization...")
    if use_ema and ema is not None and epoch != 'final':
        ema.apply_shadow()

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            out = model(images)
            outputs = model_cls_logits_only(out)
            pred = outputs.argmax(1)

            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    if use_ema and ema is not None:
        ema.restore()

    class_names = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger']
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)

    epoch_info = f"(Epoch {epoch})" if epoch is not None else ""
    suffix = f" [{tag}]" if tag else ""
    print(f"\nClassification Report {epoch_info}{suffix}:")
    print(report)

    class_report_dict = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    print("\nPer-Class Recall:")
    for i, class_name in enumerate(class_names):
        recall = class_report_dict[class_name]['recall']
        print(f"{class_name}: {recall:.4f}")

    cm = confusion_matrix(all_targets, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    cm_name = f"confusion_matrix{tag}.png" if tag else "confusion_matrix.png"
    cm_path = os.path.join(checkpoint_dir, cm_name)
    plt.savefig(cm_path)
    plt.close()
    print(f"\nConfusion matrix saved to: {cm_path}")

    cm_normalized = confusion_matrix(all_targets, all_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    cm_norm_name = f"confusion_matrix_normalized{tag}.png" if tag else "confusion_matrix_normalized.png"
    cm_norm_path = os.path.join(checkpoint_dir, cm_norm_name)
    plt.savefig(cm_norm_path)
    plt.close()
    print(f"\nNormalized confusion matrix saved to: {cm_norm_path}")


def _infinite_loader(loader):
    it = iter(loader)
    while True:
        try:
            yield next(it)
        except StopIteration:
            it = iter(loader)


def _harmonic_mean_val_acc(src_acc_pct, tgt_acc_pct):
    """Val Src / Val Tgt 准确率（百分比 0–100）的调和平均；任一侧 <=0 时返回 0。"""
    if src_acc_pct <= 0 or tgt_acc_pct <= 0:
        return 0.0
    return 2.0 * src_acc_pct * tgt_acc_pct / (src_acc_pct + tgt_acc_pct)


def _domain_lambda_for_step(epoch, step_idx, steps_per_epoch):
    """线性从 0 增长到 LAMBDA_DOMAIN，在 DOMAIN_LAMBDA_RAMP_EPOCHS 个 epoch 内完成；0 表示全程常数。"""
    if DOMAIN_LAMBDA_RAMP_EPOCHS <= 0:
        return LAMBDA_DOMAIN
    global_p = (epoch - 1) + (step_idx + 1) / max(steps_per_epoch, 1)
    ramp = min(1.0, global_p / float(DOMAIN_LAMBDA_RAMP_EPOCHS))
    return LAMBDA_DOMAIN * ramp


def _run_validation_split(model, loader, criterion_cls, domain_val_label):
    """domain_val_label: 源域验证为 0，目标域验证为 1（用于 Domain Accuracy）。"""
    correct = total = 0
    val_loss = 0.0
    all_preds = []
    all_targets = []
    dom_correct = dom_total = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            n = images.size(0)
            out = model(images)
            cls_logits = model_cls_logits_only(out)
            val_loss += criterion_cls(cls_logits, targets).item()
            pred = cls_logits.argmax(1)
            correct += (pred == targets).sum().item()
            total += n
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

            if isinstance(out, tuple) and len(out) == 2:
                _, dom_logits = out
                dom_labels = torch.full((n,), domain_val_label, dtype=torch.long, device=images.device)
                dom_pred = dom_logits.argmax(1)
                dom_correct += (dom_pred == dom_labels).sum().item()
                dom_total += n

    acc = 100.0 * correct / max(total, 1)
    avg_loss = val_loss / max(len(loader), 1)
    macro_recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    dom_acc = 100.0 * dom_correct / max(dom_total, 1) if dom_total > 0 else 0.0
    return avg_loss, acc, macro_recall, macro_f1, dom_acc


def main(rank, world_size):
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs("runs", exist_ok=True)
        os.makedirs(tb_log_dir, exist_ok=True)
        sys.stdout = Logger(log_path)
        sys.stderr = sys.stdout

    if rank == 0:
        print("DDP Initializing...\n")
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29501'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    if rank == 0:
        print("Loading Dataset...\n")
    source_train_dataset = AffectNetDataset(
        SOURCE_DATA_DIR, transform=train_transform, EMOTION_LABELs=EMOTION_LABELS, IMAGE_SIZE=IMAGE_SIZE)
    target_train_dataset = AffectNetDataset(
        TARGET_DATA_DIR, transform=train_transform_target, EMOTION_LABELs=EMOTION_LABELS, IMAGE_SIZE=IMAGE_SIZE)
    source_val_dataset = AffectNetDataset(
        SOURCE_VAL_DIR, transform=val_transform, EMOTION_LABELs=EMOTION_LABELS, IMAGE_SIZE=IMAGE_SIZE)
    target_val_dataset = AffectNetDataset(
        TARGET_VAL_DIR, transform=val_transform, EMOTION_LABELs=EMOTION_LABELS, IMAGE_SIZE=IMAGE_SIZE)

    if rank == 0:
        print("Visualizing Samples (source train / target train)...\n")
        visualize_samples(source_train_dataset, split="source")
        visualize_samples(target_train_dataset, split="target")

    if rank == 0:
        print("Creating Training DataLoaders (source / target)...\n")
    if world_size > 1:
        if rank == 0:
            print("Using DistributedSampler for multi-GPU training...\n")
        source_sampler = DistributedSampler(source_train_dataset, num_replicas=world_size, rank=rank)
        target_sampler = DistributedSampler(target_train_dataset, num_replicas=world_size, rank=rank)
        source_train_loader = DataLoader(
            source_train_dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=source_sampler,
            num_workers=8, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)
        target_train_loader = DataLoader(
            target_train_dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=target_sampler,
            num_workers=8, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)
    else:
        # 不按类重采样：保持各域内自然分布，类别不平衡仍由下方 CE 的 class_weights 处理
        if rank == 0:
            print("Using shuffle (no weighted sampling) for single GPU training...\n")
        source_train_loader = DataLoader(
            source_train_dataset, batch_size=BATCH_SIZE_PER_GPU, shuffle=True,
            num_workers=8, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)
        target_train_loader = DataLoader(
            target_train_dataset, batch_size=BATCH_SIZE_PER_GPU, shuffle=True,
            num_workers=8, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)

    if SHOW_DATALOADER_INFO and rank == 0:
        print("统计 source_train_loader 每个类别加载的样本数:")
        cnt = [0] * NUM_CLASSES
        for batch in source_train_loader:
            _, targets = batch
            for t in targets:
                cnt[int(t)] += 1
        for i, c in enumerate(cnt):
            print(f"  类别 {i}: {c} 条")
        if world_size > 1:
            dist.barrier()

    if rank == 0:
        print("Creating Validation Loaders (source / target)...\n")
    source_val_loader = DataLoader(
        source_val_dataset, batch_size=128, shuffle=False,
        num_workers=8, pin_memory=True, persistent_workers=True)
    target_val_loader = DataLoader(
        target_val_dataset, batch_size=128, shuffle=False,
        num_workers=8, pin_memory=True, persistent_workers=True)

    steps_per_epoch = max(len(source_train_loader), len(target_train_loader))

    if rank == 0:
        print("Creating Model (DANN)...\n")
    base = timm.create_model(
        MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES, drop_rate=DROP_RATE).cuda()
    model = DANNModel(base, domain_hidden=DOMAIN_CLASSIFIER_HIDDEN).cuda()

    if rank == 0:
        show_paramater()

    model = DDP(model, device_ids=[rank])

    ema = None
    if USE_EMA and rank == 0:
        ema = EMA(model.module if hasattr(model, 'module') else model, decay=EMA_DECAY)
        ema.register()

    if OPTIMIZER_TYPE == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=BASE_LR * world_size, weight_decay=WEIGHT_DECAY, momentum=MOMENTUM)
    elif OPTIMIZER_TYPE == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=BASE_LR * world_size, weight_decay=WEIGHT_DECAY)
    elif OPTIMIZER_TYPE == "AdamW":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=BASE_LR * world_size, weight_decay=WEIGHT_DECAY)
    else:
        raise ValueError(f"Unsupported optimizer type: {OPTIMIZER_TYPE}")

    if SCHEDULER_TYPE == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=SCHEDULER_PATIENCE, factor=SCHEDULER_FACTOR,
            threshold=MIN_DELTA, threshold_mode='abs')
    elif SCHEDULER_TYPE == 'CosineAnnealingWarmRestarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_MULT, eta_min=ETA_MIN)
    elif SCHEDULER_TYPE == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=ETA_MIN)
    else:
        raise ValueError(f"Unsupported SCHEDULER_TYPE: {SCHEDULER_TYPE}")

    class_counts = np.bincount(source_train_dataset.labels, minlength=NUM_CLASSES)
    class_counts_t = torch.tensor(class_counts, dtype=torch.float).cuda()
    class_weights = 1.0 / class_counts_t.clamp(min=1.0)
    class_weights = class_weights / class_weights.mean()

    if rank == 0:
        print("Class counts (source train):", class_counts)
        print("Class weights:", class_weights.cpu().numpy())

    if LOSS_FUNCTION_TYPE == "FocalLoss":
        criterion = FocalLoss(
            gamma=FOCAL_GAMMA, weight=class_weights, label_smoothing=LABEL_SMOOTHING).cuda()
    elif LOSS_FUNCTION_TYPE == "CrossEntropy":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING).cuda()
    else:
        raise ValueError(f"Unsupported LOSS_FUNCTION_TYPE: {LOSS_FUNCTION_TYPE}")

    domain_criterion = nn.CrossEntropyLoss().cuda()

    scaler = GradScaler()

    if rank == 0:
        writer = SummaryWriter(log_dir=tb_log_dir)

    best_harmonic_val_acc = 0.0
    patience_counter = 0
    used_ema_for_val = False

    if rank == 0:
        print("Starting Training...\n")

    for epoch in range(1, EPOCHS + 1):
        if world_size > 1:
            source_sampler.set_epoch(epoch)
            target_sampler.set_epoch(epoch)

        model.train()
        pbar = tqdm(range(steps_per_epoch), desc=f"Rank{rank} Epoch {epoch:02d}") if rank == 0 else range(steps_per_epoch)

        train_correct_s = train_total_s = 0
        train_correct_t = train_total_t = 0
        train_correct_d = train_total_d = 0
        train_loss_sum = 0.0
        train_cls_s_sum = train_cls_t_sum = train_dom_sum = 0.0
        loss_batches = 0

        if epoch <= WARMUP_EPOCHS:
            warmup_lr = WARMUP_LR + (BASE_LR * world_size - WARMUP_LR) * (epoch - 1) / max(WARMUP_EPOCHS - 1, 1)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
            if rank == 0:
                print(f"Warmup phase: setting learning rate to {warmup_lr:.6f}")

        iter_s = _infinite_loader(source_train_loader)
        iter_t = _infinite_loader(target_train_loader)

        for step_idx, _ in enumerate(pbar):
            xs, ys = next(iter_s)
            xt, yt = next(iter_t)
            xs = xs.cuda(non_blocking=True)
            ys = ys.cuda(non_blocking=True)
            xt = xt.cuda(non_blocking=True)
            yt = yt.cuda(non_blocking=True)

            use_mixup = False
            targets_a = targets_b = None
            lam = 1.0
            if USE_MIXUP_CUTMIX:
                use_mixup = True
                if random.random() < 0.5:
                    xs, targets_a, targets_b, lam = mixup_data(xs, ys, MIXUP_ALPHA)
                else:
                    xs, targets_a, targets_b, lam = cutmix_data(xs, ys, CUTMIX_ALPHA)

            x_cat = torch.cat([xs, xt], dim=0)
            n_s = xs.size(0)
            n_t = xt.size(0)
            domain_labels = torch.cat([
                torch.zeros(n_s, dtype=torch.long, device=xs.device),
                torch.ones(n_t, dtype=torch.long, device=xs.device),
            ], dim=0)

            lam_eff = _domain_lambda_for_step(epoch, step_idx, steps_per_epoch)
            model.module.set_grl_alpha(1.0)

            with autocast('cuda'):
                cls_logits, domain_logits = model(x_cat)
                cls_s = cls_logits[:n_s]
                cls_t = cls_logits[n_s:]

                if use_mixup:
                    loss_cls_s = lam * criterion(cls_s, targets_a) + (1 - lam) * criterion(cls_s, targets_b)
                else:
                    loss_cls_s = criterion(cls_s, ys)

                loss_cls_t = criterion(cls_t, yt)
                loss_dom = domain_criterion(domain_logits, domain_labels)
                loss = loss_cls_s + loss_cls_t + lam_eff * loss_dom

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            if USE_EMA and ema is not None:
                ema.update()

            with torch.no_grad():
                pred_s = cls_s.argmax(1)
                if use_mixup:
                    train_total_s += ys.size(0)
                    train_correct_s += (pred_s == ys).sum().item()
                else:
                    train_total_s += ys.size(0)
                    train_correct_s += (pred_s == ys).sum().item()

                pred_t = cls_t.argmax(1)
                train_total_t += yt.size(0)
                train_correct_t += (pred_t == yt).sum().item()

                dom_pred = domain_logits.argmax(1)
                train_total_d += domain_labels.size(0)
                train_correct_d += (dom_pred == domain_labels).sum().item()

            li = loss.item()
            train_loss_sum += li
            train_cls_s_sum += loss_cls_s.item()
            train_cls_t_sum += loss_cls_t.item()
            train_dom_sum += loss_dom.item()
            loss_batches += 1

            if rank == 0 and isinstance(pbar, tqdm):
                acc_s = 100. * train_correct_s / max(train_total_s, 1)
                acc_t = 100. * train_correct_t / max(train_total_t, 1)
                acc_d = 100. * train_correct_d / max(train_total_d, 1)
                lam_cur = _domain_lambda_for_step(epoch, step_idx, steps_per_epoch)
                pbar.set_postfix({
                    'Loss': f'{train_loss_sum / loss_batches:.4f}',
                    'SrcAcc': f'{acc_s:.2f}%',
                    'TgtAcc': f'{acc_t:.2f}%',
                    'DomAcc': f'{acc_d:.2f}%',
                    'λ_dom': f'{lam_cur:.3f}',
                    'LR': f'{optimizer.param_groups[0]["lr"]:.6f}',
                })

        if world_size > 1:
            dist.barrier()

        if rank == 0:
            epoch_train_loss = train_loss_sum / max(loss_batches, 1)
            src_acc = 100. * train_correct_s / max(train_total_s, 1)
            tgt_acc = 100. * train_correct_t / max(train_total_t, 1)
            dom_acc = 100. * train_correct_d / max(train_total_d, 1)
            print(
                f"\nEpoch {epoch:02d} - Train Loss: {epoch_train_loss:.4f}, "
                f"Cls Src: {train_cls_s_sum / max(loss_batches, 1):.4f}, "
                f"Cls Tgt: {train_cls_t_sum / max(loss_batches, 1):.4f}, "
                f"Domain: {train_dom_sum / max(loss_batches, 1):.4f}"
            )
            print(
                f"Epoch {epoch:02d} - [Train] Source Acc: {src_acc:.2f}% | "
                f"Target Acc: {tgt_acc:.2f}% | Domain Acc: {dom_acc:.2f}%"
            )

            writer.add_scalar('Train/Loss', epoch_train_loss, epoch)
            writer.add_scalar('Train/Cls_Source', train_cls_s_sum / max(loss_batches, 1), epoch)
            writer.add_scalar('Train/Cls_Target', train_cls_t_sum / max(loss_batches, 1), epoch)
            writer.add_scalar('Train/Domain_Loss', train_dom_sum / max(loss_batches, 1), epoch)
            writer.add_scalar('Train/Source_Acc', src_acc, epoch)
            writer.add_scalar('Train/Target_Acc', tgt_acc, epoch)
            writer.add_scalar('Train/Domain_Acc', dom_acc, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)

        if rank == 0 and SAVE_EACH_5 and epoch % 5 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pth")
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_harmonic_val_acc,
                'patience_counter': patience_counter,
            }
            if USE_EMA and ema is not None:
                ema.apply_shadow()
                save_dict['ema_state_dict'] = model.module.state_dict()
                ema.restore()
            torch.save(save_dict, checkpoint_path)
            print(f"→ Checkpoint saved: {checkpoint_path}")

        if rank == 0 and epoch % 5 == 0:
            print("\nComputing Train Accuracy with original images (no Mixup/CutMix)...")
            if USE_EMA and ema is not None:
                ema.apply_shadow()
            model.eval()
            model.module.set_grl_alpha(1.0)
            c_s = t_s = c_t = t_t = c_d = t_d = 0
            with torch.no_grad():
                iter_se = _infinite_loader(source_train_loader)
                iter_te = _infinite_loader(target_train_loader)
                for _ in range(steps_per_epoch):
                    ims, lbs = next(iter_se)
                    imt, lbt = next(iter_te)
                    ims = ims.cuda(non_blocking=True)
                    lbs = lbs.cuda(non_blocking=True)
                    imt = imt.cuda(non_blocking=True)
                    lbt = lbt.cuda(non_blocking=True)
                    x_cat = torch.cat([ims, imt], dim=0)
                    ns = ims.size(0)
                    dom_lab = torch.cat([
                        torch.zeros(ns, dtype=torch.long, device=ims.device),
                        torch.ones(imt.size(0), dtype=torch.long, device=ims.device),
                    ])
                    cls_logits, dom_logits = model(x_cat)
                    ps = cls_logits[:ns].argmax(1)
                    pt = cls_logits[ns:].argmax(1)
                    pd = dom_logits.argmax(1)
                    t_s += lbs.size(0)
                    c_s += (ps == lbs).sum().item()
                    t_t += lbt.size(0)
                    c_t += (pt == lbt).sum().item()
                    t_d += dom_lab.size(0)
                    c_d += (pd == dom_lab).sum().item()
            if USE_EMA and ema is not None:
                ema.restore()
            acc_s_o = 100.0 * c_s / max(t_s, 1)
            acc_t_o = 100.0 * c_t / max(t_t, 1)
            acc_d_o = 100.0 * c_d / max(t_d, 1)
            print(
                f"Epoch {epoch:02d} - [Train/Orig] Source Acc: {acc_s_o:.2f}% | "
                f"Target Acc: {acc_t_o:.2f}% | Domain Acc: {acc_d_o:.2f}%"
            )
            writer.add_scalar('Train/Source_Acc_Original', acc_s_o, epoch)
            writer.add_scalar('Train/Target_Acc_Original', acc_t_o, epoch)
            writer.add_scalar('Train/Domain_Acc_Original', acc_d_o, epoch)

        harmonic_val_acc = 0.0
        stop_training = False
        if rank == 0:
            if USE_EMA and ema is not None:
                ema.apply_shadow()
                used_ema_for_val = True

            model.eval()
            model.module.set_grl_alpha(1.0)

            src_loss, src_acc, src_mr, src_f1, src_dom_acc = _run_validation_split(
                model, source_val_loader, criterion, domain_val_label=0)
            tgt_loss, tgt_acc, tgt_mr, tgt_f1, tgt_dom_acc = _run_validation_split(
                model, target_val_loader, criterion, domain_val_label=1)

            if USE_EMA and ema is not None:
                ema.restore()
                used_ema_for_val = False

            harmonic_val_acc = _harmonic_mean_val_acc(src_acc, tgt_acc)
            print(
                f"Epoch {epoch:02d} | Val Src Loss: {src_loss:.4f} | Val Src Acc: {src_acc:.3f}% | "
                f"Macro Recall: {src_mr:.4f} | Macro F1: {src_f1:.4f} | Domain Acc: {src_dom_acc:.2f}%"
            )
            print(
                f"Epoch {epoch:02d} | Val Tgt Loss: {tgt_loss:.4f} | Val Tgt Acc: {tgt_acc:.3f}% | "
                f"Macro Recall: {tgt_mr:.4f} | Macro F1: {tgt_f1:.4f} | Domain Acc: {tgt_dom_acc:.2f}%"
            )
            dom_val_mean = 0.5 * (src_dom_acc + tgt_dom_acc)
            print(
                f"Epoch {epoch:02d} - [Val] Source Acc: {src_acc:.2f}% | "
                f"Target Acc: {tgt_acc:.2f}% | Harmonic Val Acc: {harmonic_val_acc:.3f}% | "
                f"Domain Acc: {dom_val_mean:.2f}%"
            )

            writer.add_scalar('Validation/Source_Loss', src_loss, epoch)
            writer.add_scalar('Validation/Source_Acc', src_acc, epoch)
            writer.add_scalar('Validation/Target_Loss', tgt_loss, epoch)
            writer.add_scalar('Validation/Target_Acc', tgt_acc, epoch)
            writer.add_scalar('Validation/Harmonic_SrcTgt_Acc', harmonic_val_acc, epoch)
            writer.add_scalar('Validation/Domain_Acc_SourceSplit', src_dom_acc, epoch)
            writer.add_scalar('Validation/Domain_Acc_TargetSplit', tgt_dom_acc, epoch)
            writer.add_scalar('Validation/Domain_Acc_Mean', dom_val_mean, epoch)
            writer.add_scalar('Validation/Macro_Recall_Source', src_mr, epoch)
            writer.add_scalar('Validation/Macro_F1_Source', src_f1, epoch)
            writer.add_scalar('Validation/Macro_Recall_Target', tgt_mr, epoch)
            writer.add_scalar('Validation/Macro_F1_Target', tgt_f1, epoch)

            if harmonic_val_acc > best_harmonic_val_acc + MIN_DELTA:
                best_harmonic_val_acc = harmonic_val_acc
                patience_counter = 0
                best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
                if USE_EMA and ema is not None:
                    if not used_ema_for_val:
                        ema.apply_shadow()
                    torch.save(model.module.state_dict(), best_model_path)
                    if not used_ema_for_val:
                        ema.restore()
                else:
                    torch.save(model.module.state_dict(), best_model_path)
                print(
                    f"→ Best model saved! Val harmonic acc (src,tgt): {best_harmonic_val_acc:.3f}% "
                    f"(MIN_DELTA={MIN_DELTA})\n"
                )
                writer.add_scalar('Best Harmonic Val SrcTgt Acc', best_harmonic_val_acc, epoch)

                eval_and_visualize(
                    model, source_val_loader, checkpoint_dir, epoch=epoch,
                    use_ema=USE_EMA, ema=ema, tag="_source")
                eval_and_visualize(
                    model, target_val_loader, checkpoint_dir, epoch=epoch,
                    use_ema=USE_EMA, ema=ema, tag="_target")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(
                        f"Early stopping triggered after {epoch} epochs "
                        f"(Val Src/Tgt harmonic acc 连续 {PATIENCE} 个 epoch 未超过历史最佳 + MIN_DELTA={MIN_DELTA})."
                    )
                    stop_training = True

        if world_size > 1:
            harm_t = torch.tensor([harmonic_val_acc], dtype=torch.float32, device=f'cuda:{rank}')
            dist.broadcast(harm_t, src=0)
            harmonic_sync = harm_t.item()
            stop_t = torch.tensor([1 if stop_training else 0], dtype=torch.int32, device=f'cuda:{rank}')
            dist.broadcast(stop_t, src=0)
            if epoch > WARMUP_EPOCHS:
                if SCHEDULER_TYPE == 'ReduceLROnPlateau':
                    scheduler.step(harmonic_sync)
                elif SCHEDULER_TYPE == 'CosineAnnealingWarmRestarts':
                    scheduler.step(epoch - WARMUP_EPOCHS)
                elif SCHEDULER_TYPE == 'CosineAnnealingLR':
                    scheduler.step()
                else:
                    raise ValueError(f"Invalid scheduler type: {SCHEDULER_TYPE}")
            dist.barrier()
            if stop_t.item() != 0:
                break
        else:
            if epoch > WARMUP_EPOCHS:
                if SCHEDULER_TYPE == 'ReduceLROnPlateau':
                    scheduler.step(harmonic_val_acc)
                elif SCHEDULER_TYPE == 'CosineAnnealingWarmRestarts':
                    scheduler.step(epoch - WARMUP_EPOCHS)
                elif SCHEDULER_TYPE == 'CosineAnnealingLR':
                    scheduler.step()
                else:
                    raise ValueError(f"Invalid scheduler type: {SCHEDULER_TYPE}")
            if stop_training:
                break

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print("\nTraining completed.")
        best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
        model.module.load_state_dict(torch.load(best_model_path, map_location='cuda'))
        eval_and_visualize(
            model, source_val_loader, checkpoint_dir, epoch="final",
            use_ema=USE_EMA, ema=ema, tag="_source")
        eval_and_visualize(
            model, target_val_loader, checkpoint_dir, epoch="final",
            use_ema=USE_EMA, ema=ema, tag="_target")

    if rank == 0:
        writer.close()

    dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser(description="DANN domain adaptation training (EfficientNet)")
    p.add_argument('--source_data_dir', type=str, default=None, help='源域训练数据根目录（按情绪子文件夹）')
    p.add_argument('--target_data_dir', type=str, default=None, help='目标域训练数据根目录')
    p.add_argument('--source_val_dir', type=str, default=None, help='源域验证数据根目录')
    p.add_argument('--target_val_dir', type=str, default=None, help='目标域验证数据根目录')
    p.add_argument('--lambda_domain', type=float, default=None, help='域对抗损失系数（对应总损失中的 lambda）')
    p.add_argument('--domain_lambda_ramp_epochs', type=int, default=None,
                   help='域损失权重线性预热 epoch 数；0 表示 lambda 常数；>0 时有效系数为 lambda * min(1, epoch/ramp)')
    p.add_argument('--domain_classifier_hidden', type=int, default=None, help='域分类器隐藏层维度')
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.source_data_dir is not None:
        SOURCE_DATA_DIR = args.source_data_dir
    if args.target_data_dir is not None:
        TARGET_DATA_DIR = args.target_data_dir
    if args.source_val_dir is not None:
        SOURCE_VAL_DIR = args.source_val_dir
    if args.target_val_dir is not None:
        TARGET_VAL_DIR = args.target_val_dir
    if args.lambda_domain is not None:
        LAMBDA_DOMAIN = args.lambda_domain
    if args.domain_lambda_ramp_epochs is not None:
        DOMAIN_LAMBDA_RAMP_EPOCHS = args.domain_lambda_ramp_epochs
    if args.domain_classifier_hidden is not None:
        DOMAIN_CLASSIFIER_HIDDEN = args.domain_classifier_hidden

    world_size = torch.cuda.device_count()
    mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)
