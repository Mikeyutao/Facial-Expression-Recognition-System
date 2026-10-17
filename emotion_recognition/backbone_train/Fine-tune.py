#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings("ignore")
import os
import sys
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
from torch.utils.data import DataLoader, WeightedRandomSampler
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

IMAGE_SIZE = 224

# ==================== EMA 类（与 train_4 一致） ====================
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


# ==================== Mixup / CutMix（与 train_4 一致） ====================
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
    x = x.clone()
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

# ==================== 数据集选择（轻量微调） ====================

IMG_ROOT_TRAIN = '/data/yutao1.sun/code/facial-reco/facial-data/RAF-DB/train_new'
IMG_ROOT_VAL = '/data/yutao1.sun/code/facial-reco/facial-data/RAF-DB/test'
# EMOTION_LABELS = {
#     'neutral': 0,
#     'happy': 1,
#     'sad': 2,
#     'surprise': 3,
#     'fear': 4,
#     'disgust': 5,
#     'angry': 6,
# }

EMOTION_LABELS = {
    'Neutral' : 0,
    'Happiness' : 1,
    'Sadness' : 2,
    'Surprise' : 3,
    'Fear' : 4,
    'Disgust' : 5,
    'Anger' : 6,
}


# 用于可视化和报告的类别名（按索引排序）
CLASS_NAMES = [name for name, _ in sorted(EMOTION_LABELS.items(), key=lambda x: x[1])]

# 微调：轻量数据增强，与 train_4 风格一致但强度略弱
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.4),
    A.Rotate(limit=10, p=0.3),
    A.GaussNoise(var_limit=(5, 20), p=0.25),
    A.CoarseDropout(max_holes=4, max_height=24, max_width=24, fill_value=0, p=0.25),
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# ==================== 微调配置 ====================

NUM_CLASSES = 7
MODEL_NAME = "tf_efficientnetv2_s"
PRETRAINED_PATH = '/data/yutao1.sun/code/facial-reco/Efficientnet_train/runs/20260311-184405(65.8%)/models/best_model.pth'


# 微调：小学习率、适中 epoch、早停
BATCH_SIZE_PER_GPU = 64
EPOCHS = 80
BASE_LR = 1e-4

WARMUP_EPOCHS = 5
WARMUP_LR = 1e-6

PATIENCE = 15
MIN_DELTA = 0.001

DROP_RATE = 0.2
WEIGHT_DECAY = 5e-4

# 微调可选：EMA 与 Mixup/CutMix（与 train_4 一致，小数据集也可用）
USE_EMA = True
EMA_DECAY = 0.999
USE_MIXUP_CUTMIX = True
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 0.2

SCHEDULER_TYPE = "CosineAnnealingWarmRestarts"
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
LABEL_SMOOTHING = 0.05
T_0 = 15
T_MULT = 2
ETA_MIN = 1e-7
T_MAX = 60

# 每 5 个 epoch 保存一次 checkpoint（可选）
SAVE_EACH_5 = False

GPU_LIST = ["7"]
SHOW_DATALOADER_INFO = False

os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(GPU_LIST)

def show_paramater():
    print("--" * 20)
    print("参数配置：")
    print(f"脚本名称：Fine-tune.py")
    print(f"IMG_SIZE(训练图像大小): {IMAGE_SIZE}")
    print(f"MODEL_NAME(模型 backbone 名称): {MODEL_NAME}")
    print(f"训练集路径：{IMG_ROOT_TRAIN}")
    print(f"验证集路径：{IMG_ROOT_VAL}")
    print(f"PRETRAINED_PATH(预训练模型路径): {PRETRAINED_PATH}")
    print(f"NUM_CLASSES(类别数): {NUM_CLASSES}")
    print(f"IMG_ROOT_TRAIN(训练集路径): {IMG_ROOT_TRAIN}")
    print(f"IMG_ROOT_VAL(验证集路径): {IMG_ROOT_VAL}")
    print(f"BATCH_SIZE_PER_GPU(每个 GPU 的 batch size): {BATCH_SIZE_PER_GPU}")
    print(f"EPOCHS(训练批次): {EPOCHS}")
    print(f"BASE_LR(基础学习率): {BASE_LR}")
    print(f"WARMUP_EPOCHS(预热训练批次): {WARMUP_EPOCHS}")
    print(f"WARMUP_LR(预热学习率): {WARMUP_LR}")
    print(f"DROP_RATE(丢弃率): {DROP_RATE}")
    print(f"WEIGHT_DECAY(权重衰减): {WEIGHT_DECAY}")
    print(f"PATIENCE(早停容忍度): {PATIENCE}")
    print(f"MIN_DELTA(早停最小变化): {MIN_DELTA}")
    print(f"USE_EMA(使用 EMA): {USE_EMA}")
    if USE_EMA:
        print(f"EMA_DECAY(EMA 衰减率): {EMA_DECAY}")
    print(f"USE_MIXUP_CUTMIX(使用 Mixup/CutMix): {USE_MIXUP_CUTMIX}")
    if USE_MIXUP_CUTMIX:
        print(f"MIXUP_ALPHA(Mixup 参数): {MIXUP_ALPHA}")
        print(f"CUTMIX_ALPHA(CutMix 参数): {CUTMIX_ALPHA}")
    print(f"SAVE_EACH_5(每 5 个 epoch 保存模型): {SAVE_EACH_5}")
    print(f"SCHEDULER_TYPE(学习率调度器类型): {SCHEDULER_TYPE}")
    if SCHEDULER_TYPE == "ReduceLROnPlateau":
        print(f"SCHEDULER_PATIENCE(学习率调整容忍度): {SCHEDULER_PATIENCE}")
        print(f"SCHEDULER_FACTOR(学习率调整因子): {SCHEDULER_FACTOR}")
    if SCHEDULER_TYPE == "CosineAnnealingWarmRestarts":
        print(f"T_0(初始学习率周期): {T_0}")
        print(f"T_MULT(学习率周期倍增因子): {T_MULT}")
    print(f"LABEL_SMOOTHING(标签平滑参数): {LABEL_SMOOTHING}")
    print(f"ETA_MIN(最小学习率): {ETA_MIN}")
    print(f"USING_GPU(使用的 GPU 列表): {GPU_LIST}")
    print("\n\n数据增强方式：")
    print(train_transform)
    print("--" * 20)

# 在训练开始时创建对应目录
timestamp = time.strftime("%Y%m%d-%H%M%S")
checkpoint_dir = f"runs/{timestamp}/models"
log_dir = f"runs/{timestamp}"
log_path = os.path.join(log_dir, f"{timestamp}.log")
tb_log_dir = f"runs/{timestamp}"

#日志记录方法
class Logger(object):
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, "a", encoding="utf-8")
        self.buffer = ""
    
    def write(self, message):
        self.terminal.write(message)
        if "Rank0 Epoch" in message and "%" in message and "[" in message and "]" in message:
            self.buffer = message
        elif "Epoch" in message and ("Train Loss" in message or "Val Loss" in message):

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


def visualize_samples(dataset, num_samples=8):
    """从数据集中随机选取样本并保存为图片"""
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        
        # 转为 numpy 并反归一化
        img_np = image.permute(1, 2, 0).cpu().numpy()  
        img_np = img_np * std + mean                  
        img_np = np.clip(img_np, 0, 1)                  
        img_np = (img_np * 255).astype(np.uint8)
        
        axes[i].imshow(img_np)
        axes[i].set_title(f'Label: {CLASS_NAMES[label]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    #展示训练图片
    plt.savefig(f'{tb_log_dir}/train_example.png')
    plt.close()
    print(f"Sample images saved to train_example.png")


def eval_and_visualize(model, val_loader, checkpoint_dir, epoch=None, use_ema=None, ema=None):
    """评估并可视化：分类报告、混淆矩阵（与 train_4 一致，使用 CLASS_NAMES）"""
    print("\nPerforming evaluation and visualization...")
    if use_ema and ema is not None and epoch != "final":
        ema.apply_shadow()
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            outputs = model(images)
            pred = outputs.argmax(1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    if use_ema and ema is not None:
        ema.restore()
    report = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, digits=4)
    epoch_info = f"(Epoch {epoch})" if epoch is not None else ""
    print(f"\nClassification Report {epoch_info}:")
    print(report)
    class_report_dict = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, output_dict=True)
    print("\nPer-Class Recall:")
    for name in CLASS_NAMES:
        recall = class_report_dict[name]["recall"]
        print(f"{name}: {recall:.4f}")
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    cm_path = os.path.join(checkpoint_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"\nConfusion matrix saved to: {cm_path}")
    cm_normalized = confusion_matrix(all_targets, all_preds, normalize="true")
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".3f", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    cm_norm_path = os.path.join(checkpoint_dir, "confusion_matrix_normalized.png")
    plt.savefig(cm_norm_path)
    plt.close()
    print(f"Normalized confusion matrix saved to: {cm_norm_path}")


def main(rank, world_size):

    print("Finetune Training \n")

    # 日志和目录创建
    if rank == 0:
        # 创建log和bestmodels/timestamp目录
        #os.makedirs("bestmodels", exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        # 创建 tensorboard 日志目录
        os.makedirs("runs", exist_ok=True)
        os.makedirs(tb_log_dir, exist_ok=True)
        sys.stdout = Logger(log_path)
        sys.stderr = sys.stdout

    # DDP 初始化

    print("DDP Initializing...\n")
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29505'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    # 数据
    print("Loading Dataset...\n")
    train_dataset = AffectNetDataset(IMG_ROOT_TRAIN, transform=train_transform,EMOTION_LABELs=EMOTION_LABELS,IMAGE_SIZE=IMAGE_SIZE)
    val_dataset   = AffectNetDataset(IMG_ROOT_VAL, transform=val_transform,EMOTION_LABELs=EMOTION_LABELS,IMAGE_SIZE=IMAGE_SIZE)

    # 训练开始前可视化一些样本
    print("Visualizing Samples...\n")
    if rank == 0:
        visualize_samples(train_dataset)

    # 根据GPU数量选择采样策略
    print("Creating Training DataLoader...\n")
    if world_size > 1:

        print("Using DistributedSampler for multi-GPU training...\n")
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
        shuffle = False
    else:
        # 单卡训练使用加权随机采样器处理类别不平衡
        print("Using WeightedRandomSampler for single GPU training...\n")
        # 计算每个样本的权重
        class_counts = np.bincount(train_dataset.labels)
        class_weights = 1.0 / class_counts
        # 为每个样本分配权重
        sample_weights = [class_weights[label] for label in train_dataset.labels]
        train_sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False  
        
    train_loader = DataLoader(train_dataset, 
                              batch_size=BATCH_SIZE_PER_GPU,
                              sampler=train_sampler, 
                              num_workers=8, 
                              pin_memory=True, 
                              drop_last=True,
                              prefetch_factor=2, 
                              persistent_workers=True)

    #统计train_loader每个类别加载的样本数
    if SHOW_DATALOADER_INFO and rank == 0:
        print("统计 train_loader 每个类别加载的样本数:")
        train_label_count = [0] * NUM_CLASSES
        for batch in train_loader:
            _, targets = batch
            for t in targets:
                train_label_count[int(t)] += 1
        for i, c in enumerate(train_label_count):
            print(f"  类别 {i}: {c} 条")

    print("Creating Validation Loader...\n")
    #调整验证集batch size
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False,
                            num_workers=8, pin_memory=True, persistent_workers=True)
     
    print("Creating Model...\n")
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_rate=DROP_RATE,
    ).cuda()

    if not os.path.isfile(PRETRAINED_PATH):
        raise FileNotFoundError(f"PRETRAINED_PATH 不存在: {PRETRAINED_PATH}")
    print(f"Loading pretrained model from {PRETRAINED_PATH}")
    checkpoint = torch.load(PRETRAINED_PATH, map_location="cuda")
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "state_dict_ema" in checkpoint:
            state_dict = checkpoint["state_dict_ema"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        if "classifier" in name or "fc" in name:
            continue
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=False)
    print("Successfully loaded pretrained weights, excluding classifier layer.")

    if rank == 0:
        show_paramater()

    model = DDP(model, device_ids=[rank])

    ema = None
    if USE_EMA and rank == 0:
        ema = EMA(model.module, decay=EMA_DECAY)
        ema.register()


    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR * world_size, weight_decay=WEIGHT_DECAY)

    if SCHEDULER_TYPE == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=SCHEDULER_PATIENCE, factor=SCHEDULER_FACTOR
        )
    elif SCHEDULER_TYPE == "CosineAnnealingWarmRestarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_MULT, eta_min=ETA_MIN
        )
    elif SCHEDULER_TYPE == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_MAX, eta_min=ETA_MIN
        )
    else:
        raise ValueError(f"Unsupported SCHEDULER_TYPE: {SCHEDULER_TYPE}")

   
    class_counts = np.bincount(train_dataset.labels)
    class_counts = torch.tensor(class_counts, dtype=torch.float).cuda()
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.mean()

    if rank == 0:
        print("Class counts:", class_counts.cpu().numpy())
        print("Class weights:", class_weights.cpu().numpy())

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING
    ).cuda()
    
    scaler = GradScaler() 

    # 初始化 TensorBoard writer (主进程)
    if rank == 0:
        writer = SummaryWriter(log_dir=tb_log_dir)

    best_acc = 0.0
    patience_counter = 0
    used_ema_for_val = False

    if rank == 0:
        print("Starting Training...\n")
    for epoch in range(1, EPOCHS + 1):
        if world_size > 1:
            train_sampler.set_epoch(epoch)
        model.train()
        pbar = tqdm(train_loader, desc=f"Rank{rank} Epoch {epoch:02d}") if rank == 0 else train_loader
        train_correct = 0
        train_total = 0
        train_loss = 0.0

        if epoch <= WARMUP_EPOCHS and WARMUP_EPOCHS >= 2:
            warmup_lr = WARMUP_LR + (BASE_LR * world_size - WARMUP_LR) * (epoch - 1) / (WARMUP_EPOCHS - 1)
            for param_group in optimizer.param_groups:
                param_group["lr"] = warmup_lr
            if rank == 0:
                print(f"Warmup phase: setting learning rate to {warmup_lr:.6f}")

        for images, targets in pbar:
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            targets_orig = targets

            if USE_MIXUP_CUTMIX:
                if random.random() < 0.5:
                    images, targets_a, targets_b, lam = mixup_data(images, targets, MIXUP_ALPHA)
                else:
                    images, targets_a, targets_b, lam = cutmix_data(images, targets, CUTMIX_ALPHA)
                use_mixup = True
            else:
                use_mixup = False

            with autocast("cuda"):
                outputs = model(images)
                if use_mixup:
                    loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
                else:
                    loss = criterion(outputs, targets)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if USE_EMA and ema is not None:
                ema.update()

            _, predicted = torch.max(outputs.data, 1)
            train_total += targets_orig.size(0)
            train_correct += (predicted == targets_orig).sum().item()
            train_loss += loss.item()

            if rank == 0:
                current_acc = 100.0 * train_correct / train_total
                current_loss = train_loss / max(1, train_total // BATCH_SIZE_PER_GPU)
                pbar.set_postfix({
                    "Loss": f"{current_loss:.4f}",
                    "Acc": f"{current_acc:.2f}%",
                    "LR": f"{optimizer.param_groups[0]['lr']:.6f}",
                })

        if rank == 0:
            epoch_train_acc = 100.0 * train_correct / train_total
            epoch_train_loss = train_loss / len(train_loader)
            print(f"\nEpoch {epoch:02d} - Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}%")
            writer.add_scalar("Train/Loss", epoch_train_loss, epoch)
            writer.add_scalar("Train/Accuracy", epoch_train_acc, epoch)
            writer.add_scalar("Learning Rate", optimizer.param_groups[0]["lr"], epoch)

        if rank == 0 and SAVE_EACH_5 and epoch % 5 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pth")
            save_dict = {
                "epoch": epoch,
                "model_state_dict": model.module.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_acc": best_acc,
                "patience_counter": patience_counter,
            }
            if USE_EMA and ema is not None:
                ema.apply_shadow()
                save_dict["model_state_dict"] = model.module.state_dict()
                ema.restore()
            torch.save(save_dict, checkpoint_path)
            print(f"→ Checkpoint saved: {checkpoint_path}")

        if rank == 0 and epoch % 5 == 0:
            print("\nComputing Train Accuracy with original images (no Mixup/CutMix)...")
            if USE_EMA and ema is not None:
                ema.apply_shadow()
            model.eval()
            train_correct_orig = 0
            train_total_orig = 0
            
            # 创建一个不使用 Mixup/CutMix 的临时评估
            with torch.no_grad():
                for images, targets in train_loader:
                    images = images.cuda(non_blocking=True)
                    targets = targets.cuda(non_blocking=True)
                    
                    outputs = model(images)
                    predicted = outputs.argmax(1)
                    
                    train_total_orig += targets.size(0)
                    train_correct_orig += (predicted == targets).sum().item()

            if USE_EMA and ema is not None:
                ema.restore()
            
            train_acc_orig = 100.0 * train_correct_orig / train_total_orig
            print(f"Epoch {epoch:02d} - Train Acc (original): {train_acc_orig:.2f}%")
            
            # 写入 TensorBoard
            writer.add_scalar('Train/Accuracy_Original', train_acc_orig, epoch)

        if rank == 0:
            if USE_EMA and ema is not None:
                ema.apply_shadow()
                used_ema_for_val = True
            model.eval()
            correct = total = 0
            val_loss = 0.0
            all_preds = []
            all_targets = []
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.cuda(non_blocking=True)
                    targets = targets.cuda(non_blocking=True)
                    outputs = model(images)
                    val_loss += criterion(outputs, targets).item()
                    pred = outputs.argmax(1)
                    correct += (pred == targets).sum().item()
                    total += targets.size(0)
                    all_preds.extend(pred.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
            if USE_EMA and ema is not None:
                ema.restore()
                used_ema_for_val = False
            acc = 100.0 * correct / total
            avg_val_loss = val_loss / len(val_loader)
            macro_recall = recall_score(all_targets, all_preds, average="macro")
            macro_f1 = f1_score(all_targets, all_preds, average="macro")
            print(f"Epoch {epoch:02d} | Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.3f}% | Macro Recall: {macro_recall:.4f} | Macro F1: {macro_f1:.4f}")
            writer.add_scalar("Validation/Loss", avg_val_loss, epoch)
            writer.add_scalar("Validation/Accuracy", acc, epoch)
            writer.add_scalar("Validation/Macro_Recall", macro_recall, epoch)
            writer.add_scalar("Validation/Macro_F1", macro_f1, epoch)
            if epoch > WARMUP_EPOCHS:
                if SCHEDULER_TYPE == "ReduceLROnPlateau":
                    scheduler.step(acc)
                elif SCHEDULER_TYPE == "CosineAnnealingWarmRestarts":
                    scheduler.step(epoch - WARMUP_EPOCHS)
                elif SCHEDULER_TYPE == "CosineAnnealingLR":
                    scheduler.step()
                else:
                    raise ValueError(f"Invalid scheduler type: {SCHEDULER_TYPE}")
            if acc > best_acc + MIN_DELTA:
                best_acc = acc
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
                print(f"→ Best model saved! {best_acc:.3f}%\n")
                writer.add_scalar("Best Validation Accuracy", best_acc, epoch)
                eval_and_visualize(model, val_loader, checkpoint_dir, epoch=epoch, use_ema=USE_EMA, ema=ema)
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"Early stopping triggered after {epoch} epochs, train stopped.")
                    break

    if rank == 0:
        print("\nTraining completed. Performing final evaluation...")
        best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
        model.module.load_state_dict(torch.load(best_model_path, map_location="cuda"))
        eval_and_visualize(model, val_loader, checkpoint_dir, epoch="final", use_ema=USE_EMA, ema=ema)

    if rank == 0:
        writer.close()
        
    # 关闭分布式进程组
    dist.destroy_process_group()

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)