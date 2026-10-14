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
try:
    from .preprocess import AffectNetDataset
except ImportError:
    # Preserve direct execution from this directory: ``python train.py``.
    from preprocess import AffectNetDataset
import numpy as np
import matplotlib.pyplot as plt
import time
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
import seaborn as sns

IMAGE_SIZE = 112


#数据增强
train_transform = A.Compose([
    # A.HorizontalFlip(p=0.5),  
    # # A.VerticalFlip(p=0.2),
    # A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    # A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.4),
    # A.CoarseDropout(max_holes=4, max_height=24, max_width=24, fill_value=0, p=0.2),
    # A.GaussNoise(var_limit=(5, 15), p=0.2),
    # # A.RandomCrop(height=200,width=200, p=0.3),
    # A.Rotate(limit=7, p=0.3),
    # A.Resize(224, 224),
    # A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    # ToTensorV2(),
    #==========================================
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
    A.Rotate(limit=10, p=0.3),
    A.GaussNoise(var_limit=(10, 30), p=0.3),    
    A.GridDropout(ratio=0.2,p=0.1),
    A.CoarseDropout(max_holes=8, max_height=32, max_width=32, fill_value=0, p=0.3), 
    A.ElasticTransform(alpha=1, sigma=50, p=0.15),  # 轻微弹性变形，模拟表情肌肉拉伸
    A.OpticalDistortion(p=0.15),                    # 轻微光学畸变
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
    #---------------------------------------------
    # A.HorizontalFlip(p=0.5),
    # A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    # A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.4),
    # A.Rotate(limit=8, p=0.3),  # 微调旋转角度
    # A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    # A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    # ToTensorV2(),
])

#验证集调整
val_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# ==================== 配置 ====================
#  数据集路径

IMG_ROOT_TRAIN = "/data/yutao1.sun/code/facial-reco/facial-data/AffectNet/AffectNet_2026/train"
IMG_ROOT_VAL = "/data/yutao1.sun/code/facial-reco/facial-data/AffectNet/AffectNet_2026/val"
NUM_CLASSES = 7
MODEL_NAME = "efficientnet_b0"
#标签映射列表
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
# EMOTION_LABELS = {
#             'Neutral': 0,
#             'Happiness': 1,
#             'Sadness': 2,
#             'Surprise': 3,
#             'Fear': 4,
#             'Disgust': 5,
#             'Anger': 6
#         }


#调整batch size
BATCH_SIZE_PER_GPU = 256
EPOCHS = 60
BASE_LR = 1.5e-4

# 添加warmup参数
WARMUP_EPOCHS = 3
WARMUP_LR = 5e-6

# 添加早停相关参数
PATIENCE = 20
MIN_DELTA = 0.001

DROP_RATE = 0.2
WEIGHT_DECAY= 2e-3


SCHEDULER_TYPE="CosineAnnealingLR" #ReduceLROnPlateau CosineAnnealingLR CosineAnnealingWarmRestarts可切换

#使用ReduceLROnPlateau学习率调度器时的参数
SCHEDULER_PATIENCE=5
SCHEDULER_FACTOR=0.5
LABEL_SMOOTHING=0.1
#使用ConsineAnnealingWarmRestarts学习率调度器时的参数
T_0=10
T_MULT=2
ETA_MIN=1e-6
#无restart的CosineAnnealingLR调度器参数
T_MAX=60


GPU_LIST=["6"]
SHOW_DATALOADER_INFO = False #显示加权采样后各类数据加载信息（耗时较久）

os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(GPU_LIST)

def show_paramater():
    print("--"*20)
    print("参数配置：")
    print(f"IMG_SIZE(训练图像大小): {IMAGE_SIZE}")
    print(f"MODEL_NAME(模型backbone名称): {MODEL_NAME}")
    print(f"NUM_CLASSES(类别数): {NUM_CLASSES}")
    print(f"IMG_ROOT_TRAIN(训练集路径): {IMG_ROOT_TRAIN}")
    print(f"IMG_ROOT_VAL(验证集路径): {IMG_ROOT_VAL}")
    print(f"BATCH_SIZE_PER_GPU(每个GPU的batch size): {BATCH_SIZE_PER_GPU}")
    print(f"EPOCHS(训练批次): {EPOCHS}")
    print(f"BASE_LR(基础学习率): {BASE_LR}")
    print(f"WARMUP_EPOCHS(预热训练批次): {WARMUP_EPOCHS}")
    print(f"WARMUP_LR(预热学习率): {WARMUP_LR}")
    print(f"DROP_RATE(丢弃率): {DROP_RATE}")
    print(f"WEIGHT_DECAY(权重衰减): {WEIGHT_DECAY}")
    print(f"PATIENCE(早停容忍度): {PATIENCE}")
    print(f"MIN_DELTA(早停最小变化): {MIN_DELTA}")
    print(f"SCHEDULER_TYPE(学习率调度器类型): {SCHEDULER_TYPE}")
    print(f"SCHEDULER_PATIENCE(学习率调整容忍度): {SCHEDULER_PATIENCE}")
    print(f"SCHEDULER_FACTOR(学习率调整因子): {SCHEDULER_FACTOR}")
    print(f"LABEL_SMOOTHING(标签平滑参数): {LABEL_SMOOTHING}")
    print(f'T_0(初始学习率周期): {T_0}')
    print(f'T_MULT(学习率周期倍增因子): {T_MULT}')
    print(f'ETA_MIN(最小学习率): {ETA_MIN}')
    print(f"USING_GPU(使用的GPU列表): {GPU_LIST}")

    print("\n\n数据增强方式：")
    print(train_transform)

    print("--"*20)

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


# 添加可视化函数
def visualize_samples(dataset, num_samples=8):
    """从数据集中随机选取样本并保存为图片"""
    # 定义情绪类别名称
    emotion_labels = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger']
    
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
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
        axes[i].set_title(f'Label: {emotion_labels[label]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    #展示训练图片
    plt.savefig(f'{tb_log_dir}/train_example.png')
    plt.close()
    print(f"Sample images saved to train_example.png")

def main(rank, world_size):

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
    os.environ['MASTER_PORT'] = '29501'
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
        # 多卡训练使用原有的分布式采样器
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
    model = timm.create_model(MODEL_NAME, 
                              pretrained=True, 
                              num_classes=NUM_CLASSES,
                              drop_rate=DROP_RATE).cuda() # if 'efficientnet' in MODEL_NAME else 0.0).cuda()
    
    #查看参数和模型结构（可选）
    show_paramater()
    #print("model structure:", model)


    model = DDP(model, device_ids=[rank])


    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR * world_size, weight_decay=WEIGHT_DECAY)

    if SCHEDULER_TYPE == 'ReduceLROnPlateau':
         scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 
                                                                mode='max', 
                                                                patience=SCHEDULER_PATIENCE, 
                                                                factor=SCHEDULER_FACTOR)
    elif SCHEDULER_TYPE == 'CosineAnnealingWarmRestarts':
         scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                          T_0=T_0,         
                                                                          T_mult=T_MULT,      
                                                                          eta_min=ETA_MIN)
    elif SCHEDULER_TYPE == 'CosineAnnealingLR':
         scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                                T_max=T_MAX,
                                                                eta_min=ETA_MIN)
    else:
        raise ValueError(f"Unsupported SCHEDULER_TYPE: {SCHEDULER_TYPE}")

   
    class_counts = np.bincount(train_dataset.labels)
    class_counts = torch.tensor(class_counts, dtype=torch.float).cuda()

    # 逆权重
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_weights)  # 归一化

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
    # 早停计数器
    patience_counter = 0
    
    print("Starting Training...\n")
    for epoch in range(1, EPOCHS + 1):
        # 设置采样器的epoch（分布式训练时）
        if world_size > 1:
            train_sampler.set_epoch(epoch)
        model.train()
        pbar = tqdm(train_loader, desc=f"Rank{rank} Epoch {epoch:02d}") if rank == 0 else train_loader

        # 添加训练过程中的准确率跟踪
        train_correct = 0
        train_total = 0
        train_loss = 0.0

        # warmup逻辑
        if epoch <= WARMUP_EPOCHS:
            # Warmup阶段线性增加学习率
            warmup_lr = WARMUP_LR + (BASE_LR * world_size - WARMUP_LR) * (epoch - 1) / (WARMUP_EPOCHS - 1)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
            if rank == 0:
                print(f"Warmup phase: setting learning rate to {warmup_lr:.6f}")

        for images, targets in pbar:
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)

            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, targets)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # 计算训练准确率
            _, predicted = torch.max(outputs.data, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
            train_loss += loss.item()

            # 实时更新进度条显示
            if rank == 0:
                current_acc = 100. * train_correct / train_total
                current_loss = train_loss / (train_total / BATCH_SIZE_PER_GPU)
                pbar.set_postfix({
                    'Loss': f'{current_loss:.4f}',
                    'Acc': f'{current_acc:.2f}%',
                    'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
                })

        if rank == 0:
            # 每个epoch的训练结果
            epoch_train_acc = 100. * train_correct / train_total
            epoch_train_loss = train_loss / len(train_loader)
            print(f"\nEpoch {epoch:02d} - Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}%")

            # 训练指标写入 TensorBoard
            writer.add_scalar('Train/Loss', epoch_train_loss, epoch)
            writer.add_scalar('Train/Accuracy', epoch_train_acc, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)


        # 每5个epoch保存一次模型
        if rank == 0 and epoch % 5 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_acc,
                'patience_counter': patience_counter,
            }, checkpoint_path)
            print(f"→ Checkpoint saved: {checkpoint_path}")

        # 验证过程
        if rank == 0:
            model.eval()
            correct = total = 0
            val_loss = 0.0
            
            # 用于计算评估指标的预测和真实标签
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
                    
                    # 收集预测结果和真实标签用于计算评估指标
                    all_preds.extend(pred.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
            
            acc = 100.0 * correct / total
            avg_val_loss = val_loss / len(val_loader)
            
            # 计算 Macro Recall 和 Macro F1
            macro_recall = recall_score(all_targets, all_preds, average='macro')
            macro_f1 = f1_score(all_targets, all_preds, average='macro')
            
            print(f"Epoch {epoch:02d} | Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.3f}% | Macro Recall: {macro_recall:.4f} | Macro F1: {macro_f1:.4f}")
            
            # 验证指标写入 TensorBoard
            writer.add_scalar('Validation/Loss', avg_val_loss, epoch)
            writer.add_scalar('Validation/Accuracy', acc, epoch)
            writer.add_scalar('Validation/Macro_Recall', macro_recall, epoch)
            writer.add_scalar('Validation/Macro_F1', macro_f1, epoch)
            
            # 更新学习率 (warmup阶段后才启用)
            if epoch > WARMUP_EPOCHS:
                if SCHEDULER_TYPE == 'ReduceLROnPlateau':
                    scheduler.step(acc)
                elif SCHEDULER_TYPE == 'CosineAnnealingWarmRestarts':
                    scheduler.step(epoch-WARMUP_EPOCHS)
                elif SCHEDULER_TYPE == 'CosineAnnealingLR':
                    scheduler.step()
                else:
                    raise ValueError(f"Invalid scheduler type: {SCHEDULER_TYPE}")

            # 早停机制
            if acc > best_acc + MIN_DELTA:
                best_acc = acc
                patience_counter = 0
                # 覆盖存储最佳模型到当前子目录下
                best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
                torch.save(model.module.state_dict(), best_model_path)
                print(f"→ Best model saved! {best_acc:.3f}%\n")
                
                # 最佳验证准确率写入 TensorBoard
                writer.add_scalar('Best Validation Accuracy', best_acc, epoch)
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"Early stopping triggered after {epoch} epochs,train stopped.")
                    break

    # 训练结束后进行最终评估
    if rank == 0:
        print("\nTraining completed. Performing final evaluation...")
        
        # 加载最佳模型
        best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
        model.module.load_state_dict(torch.load(best_model_path))
        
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
        
        # 生成分类报告
        class_names = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger']
        report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
        
        print("\nClassification Report:")
        print(report)
        
        # 提取 per-class recall 并打印到日志
        class_report_dict = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
        print("\nPer-Class Recall:")
        for i, class_name in enumerate(class_names):
            recall = class_report_dict[class_name]['recall']
            print(f"{class_name}: {recall:.4f}")
        
        # 生成混淆矩阵
        cm = confusion_matrix(all_targets, all_preds)
        
        # 绘制并保存混淆矩阵
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        cm_path = os.path.join(checkpoint_dir, "confusion_matrix.png")
        plt.savefig(cm_path)
        plt.close()
        print(f"\nConfusion matrix saved to: {cm_path}")
        
        # 绘制并保存归一化混淆矩阵
        cm_normalized = confusion_matrix(all_targets, all_preds, normalize='true')
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Normalized Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        cm_norm_path = os.path.join(checkpoint_dir, "confusion_matrix_normalized.png")
        plt.savefig(cm_norm_path)
        plt.close()
        print(f"\nNormalized confusion matrix saved to: {cm_norm_path}")

    # 关闭 TensorBoard writer
    if rank == 0:
        writer.close()
        
    # 关闭分布式进程组
    dist.destroy_process_group()

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)
