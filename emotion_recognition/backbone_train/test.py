#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings("ignore")
import os
import sys
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["ALBUMENTATIONS_DISABLE_VERSION_CHECK"] = "1"
os.environ["ALBUMENTATIONS_DISABLE_NETWORK"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from preprocess import AffectNetDataset
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
import argparse

IMAGE_SIZE = 224   #训练用的图像大小

#验证集调整
val_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# ==================== 配置 ====================
#  数据集路径
IMG_ROOT_TEST = "/data/yutao1.sun/code/facial-reco/facial-data/RAF-DB/test"  # 默认测试数据集路径
NUM_CLASSES = 7
MODEL_NAME = "mobilenetv3_large_100"
EMOTION_LABELS = {
            'Neutral': 0,
            'Happiness': 1,
            'Sadness': 2,
            'Surprise': 3,
            'Fear': 4,
            'Disgust': 5,
            'Anger': 6
        }
# EMOTION_LABELS = {
#             'Neutral': 0,
#             'Happy': 1,
#             'Sad': 2,
#             'Surprise': 3,
#             'Fear': 4,
#             'Disgust': 5,
#             'Anger': 6,
#             #'Contempt': 7
#         } 

BATCH_SIZE = 128

def test_model(model_path, test_data_path=None):
    """
    测试模型并输出评估指标
    
    Args:
        model_path: 模型文件路径
        test_data_path: 测试数据集路径，默认使用全局变量
    """
    if test_data_path is None:
        test_data_path = IMG_ROOT_TEST
    
    print("Loading Test Dataset...\n")
    test_dataset = AffectNetDataset(test_data_path, transform=val_transform, EMOTION_LABELs=EMOTION_LABELS, IMAGE_SIZE=IMAGE_SIZE)
    
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=8, pin_memory=True, persistent_workers=True)
    
    print("Creating Model...\n")
    model = timm.create_model(MODEL_NAME, 
                              pretrained=True, 
                              num_classes=NUM_CLASSES).cuda()
    
    # 加载模型权重
    print(f"Loading model from: {model_path}")
    state_dict = torch.load(model_path)
    
    # 如果模型是DDP模型，需要移除'module.'前缀
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = {}
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(state_dict)
    
    model = model.cuda()
    model.eval()
    
    print("Model loaded successfully!\n")
    
    # 开始测试
    all_preds = []
    all_targets = []
    
    print("Starting evaluation...\n")
    
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Testing"):
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            outputs = model(images)
            pred = outputs.argmax(1)
            
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # 计算各种评估指标
    accuracy = sum(np.array(all_preds) == np.array(all_targets)) / len(all_targets) * 100
    macro_recall = recall_score(all_targets, all_preds, average='macro')
    macro_f1 = f1_score(all_targets, all_preds, average='macro')
    
    print(f"Test Results:")
    print(f"Accuracy: {accuracy:.3f}%")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    
    # 生成分类报告
    class_names = [label for label, idx in sorted(EMOTION_LABELS.items(), key=lambda x: x[1])]  # 从EMOTION_LABELS动态生成class_names
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    
    print("\nDetailed Classification Report:")
    print(report)
    
    # 显示各类别的召回率
    class_report_dict = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    print("\nPer-Class Recall:")
    for i, class_name in enumerate(class_names):
        recall = class_report_dict[class_name]['recall']
        print(f"{class_name}: {recall:.4f}")
    
    # 生成混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)
    print("\nConfusion Matrix (rows: true labels, cols: predicted labels):")
    print(cm)
    
    # 计算每类的精确率、召回率和F1分数
    print("\nPer-class metrics:")
    for i, class_name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{class_name}: Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")

def main():
    parser = argparse.ArgumentParser(description='Test a trained model on a test dataset')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the trained model checkpoint')
    parser.add_argument('--test_data_path', type=str, default=None,
                        help='Path to the test dataset (default: uses default path)')
    parser.add_argument('--image_size', type=int, default=224,
                        help='Size of input images (default: 224)')
    
    args = parser.parse_args()
    
    global IMAGE_SIZE
    IMAGE_SIZE = args.image_size
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        print(f"Error: Model file does not exist at {args.model_path}")
        sys.exit(1)
    
    # 检查测试数据路径是否存在
    test_data_path = args.test_data_path
    if test_data_path is None:
        test_data_path = IMG_ROOT_TEST
    
    if not os.path.exists(test_data_path):
        print(f"Error: Test data path does not exist at {test_data_path}")
        sys.exit(1)
    
    # 执行测试
    test_model(args.model_path, test_data_path)

if __name__ == "__main__":
    main()