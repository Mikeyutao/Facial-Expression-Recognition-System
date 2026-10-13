import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2




class AffectNetDataset(Dataset):
    def __init__(self, data_dir, transform=None, EMOTION_LABELs=None, IMAGE_SIZE: int = 224):
        print(f"正在加载 {data_dir} ...")
        
        self.data_dir = data_dir
        self.transform = transform
        self.image_size = IMAGE_SIZE
        self.emotion_labels = EMOTION_LABELs

        # 收集所有图像路径和标签
        self.image_paths = []
        self.labels = []
        
        for emotion_folder in os.listdir(data_dir):
            emotion_path = os.path.join(data_dir, emotion_folder)
            if not os.path.isdir(emotion_path):
                continue
                
            if emotion_folder not in self.emotion_labels:
                print(f"未知的情绪类别 {emotion_folder}，已跳过")
                continue
                
            label = self.emotion_labels[emotion_folder]
            for image_file in os.listdir(emotion_path):
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(emotion_path, image_file)
                    self.image_paths.append(image_path)
                    self.labels.append(label)
        
        print(f"加载样本数: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path)
        if img is None:
            # 如果图像无法读取，返回一个默认的黑色图像
            img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)  # 修改: 调整默认图像尺寸为224x224
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 调整图像尺寸
        img = cv2.resize(img, (self.image_size, self.image_size))

        if self.transform:
            img = self.transform(image=img)['image']

        return img, label