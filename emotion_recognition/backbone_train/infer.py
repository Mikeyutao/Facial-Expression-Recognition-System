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
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import argparse
import time

IMAGE_SIZE = 224   # 训练用的图像大小

# 推理时的数据预处理
transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# ==================== 配置 ====================
NUM_CLASSES = 7
MODEL_NAME = "mobilenetv3_large_100"
# 标签映射列表
EMOTION_LABELS = {
    'Neutral': 0,
    'Happy': 1,
    'Sad': 2,
    'Surprise': 3,
    'Fear': 4,
    'Disgust': 5,
    'Anger': 6,
}

def load_image(image_path):
    """
    加载并预处理图像
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 转换颜色通道顺序(BGR -> RGB)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 应用预处理变换
    transformed = transform(image=image)
    image_tensor = transformed["image"]
    
    return image_tensor.unsqueeze(0)  # 添加batch维度

def load_model(model_path):
    """
    加载模型
    """
    print(f"正在加载模型: {model_path}")
    
    model = timm.create_model(MODEL_NAME, 
                              pretrained=False, 
                              num_classes=NUM_CLASSES)
    
    # 加载模型权重
    state_dict = torch.load(model_path, map_location='cpu')
    
    # 如果模型是DDP模型，需要移除'module.'前缀
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = {}
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(state_dict)
    
    model.eval()
    return model

def infer(image_path, model_path):
    """
    对单张图片进行推理
    """
    # 加载图像和模型
    image_tensor = load_image(image_path)
    model = load_model(model_path)
    
    # 将模型移到GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    image_tensor = image_tensor.to(device)
    
    # 重复运行100次推理
    total_infer_time = 0.0
    num_runs = 100
    
    for i in range(num_runs):
        # 推理
        start_time = time.time()
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class_idx].item()
        end_time = time.time()
        
        infer_time = end_time - start_time
        total_infer_time += infer_time
    
    # 计算平均推理时间
    avg_infer_time = total_infer_time / num_runs
    
    # 获取类别名称
    class_names = [label for label, idx in sorted(EMOTION_LABELS.items(), key=lambda x: x[1])]
    predicted_class_name = class_names[predicted_class_idx]

    print(f"单次推理时间: {infer_time:.4f}秒")
    print(f"平均推理时间 ({num_runs}次): {avg_infer_time:.4f}秒")
    print(f"预测类别: {predicted_class_name}")
    print(f"置信度: {confidence:.4f}")
    
    return predicted_class_name, confidence

def main():
    parser = argparse.ArgumentParser(description='对单张面部图片进行情感识别推理')
    parser.add_argument('--image_path', type=str, required=True, 
                        help='输入图片路径')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='训练好的模型文件路径')
    parser.add_argument('--image_size', type=int, default=224,
                        help='输入图像尺寸 (默认: 224)')
    
    args = parser.parse_args()
    
    global IMAGE_SIZE
    IMAGE_SIZE = args.image_size
    
    # 检查图像文件是否存在
    if not os.path.exists(args.image_path):
        print(f"错误: 图像文件不存在于 {args.image_path}")
        sys.exit(1)
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        print(f"错误: 模型文件不存在于 {args.model_path}")
        sys.exit(1)
    
    # 执行推理
    infer(args.image_path, args.model_path)

if __name__ == "__main__":
    main()