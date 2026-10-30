#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ONNX 模型评估脚本
评估 ONNX 格式模型在测试集上的表现
"""

import os
import sys
import cv2
import numpy as np
import onnxruntime as ort
from tqdm import tqdm
from datetime import datetime

# ==================== 配置 ====================
# 标签映射，顺序与训练脚本一致
EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger']
label_map = {
    'Neutral': 0,
    'Happy': 1,
    'Sad': 2,
    'Surprise': 3,
    'Fear': 4,
    'Disgust': 5,
    'Anger': 6
}
# label_map = {
#     'neutral': 0,
#     'happy': 1,
#     'sad': 2,
#     'surprise': 3,
#     'fear': 4,
#     'disgust': 5,
#     'angry': 6,
# }



# 图像预处理配置
IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

# 错误样本保存目录
WRONG_PRED_SAVE_DIR = "/data/yutao1.sun/code/facial-reco/Efficientnet_train/wrong_pred_onnx"


def preprocess_image(img_path):
    """
    读取并预处理图片，与训练时保持一致
    """
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    
    # 调整大小
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    
    # BGR 转 RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 归一化到 0-1
    img = img.astype(np.float32) / 255.0
    
    # 标准化
    img = (img - MEAN) / STD
    
    # 转换为 CHW 格式并添加 batch 维度
    img = np.transpose(img, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    
    return img, cv2.cvtColor(img[0].transpose(1, 2, 0), cv2.COLOR_RGB2BGR)


def load_onnx_model(onnx_path):
    """
    加载 ONNX 模型
    """
    print(f"Loading ONNX model: {onnx_path}")
    
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    print(f"✓ ONNX model loaded successfully")
    print(f"  Input name: {input_name}")
    print(f"  Output name: {output_name}")
    
    return session, input_name, output_name


def infer_image(session, input_name, img):
    """
    使用 ONNX 模型进行单张图片推理
    """
    outputs = session.run(None, {input_name: img})
    pred_idx = np.argmax(outputs[0][0])
    return pred_idx, outputs[0][0]


def save_wrong_pred(img_bgr, true_label, pred_label, save_dir, count):
    """
    保存预测错误的样本
    """
    # 在图像上绘制文字
    cv2.putText(img_bgr, f"True: {true_label}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(img_bgr, f"Predict: {pred_label}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # 保存图像
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"wrong_pred_{count}_{timestamp}.png")
    cv2.imwrite(save_path, img_bgr)
    
    return save_path


def evaluate(onnx_path, root_dir, device='cpu'):
    """
    评估 ONNX 模型在测试集上的表现
    """
    # 加载模型
    session, input_name, output_name = load_onnx_model(onnx_path)
    
    # 设置执行提供者
    if device == 'cuda' and 'CUDAExecutionProvider' in ort.get_available_providers():
        session.set_providers(['CUDAExecutionProvider'])
        print("Using CUDA for inference")
    else:
        session.set_providers(['CPUExecutionProvider'])
        print("Using CPU for inference")
    
    # 初始化结果统计
    results = {k: {'correct': 0, 'total': 0} for k in label_map.keys()}
    wrong_pred_count = 0
    
    # 创建保存目录
    os.makedirs(WRONG_PRED_SAVE_DIR, exist_ok=True)
    
    print(f"\nEvaluating on: {root_dir}")
    print(f"Wrong predictions will be saved to: {WRONG_PRED_SAVE_DIR}\n")
    
    with tqdm(total=sum(len([f for f in os.listdir(os.path.join(root_dir, k)) 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]) 
                        for k in label_map.keys() if os.path.isdir(os.path.join(root_dir, k))),
              desc="Total") as pbar:
        
        for class_name, label in label_map.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"Warning: {class_dir} not found.")
                continue
            
            img_list = [f for f in os.listdir(class_dir) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            class_pbar = tqdm(img_list, desc=f"{class_name}", leave=False)
            
            for img_name in class_pbar:
                img_path = os.path.join(class_dir, img_name)
                
                # 预处理图片
                img, img_bgr = preprocess_image(img_path)
                if img is None:
                    continue
                
                # 推理
                pred_idx, scores = infer_image(session, input_name, img)
                
                # 统计结果
                results[class_name]['total'] += 1
                
                if pred_idx == label:
                    results[class_name]['correct'] += 1
                else:
                    # 保存预测错误的样本
                    wrong_pred_count += 1
                    pred_label = EMOTION_LABELS[pred_idx]
                    save_path = save_wrong_pred(img_bgr, class_name, pred_label, 
                                               WRONG_PRED_SAVE_DIR, wrong_pred_count)
                    class_pbar.set_postfix({'wrong': wrong_pred_count})
                
                pbar.update(1)
    
    # 打印统计结果
    print("\n" + "=" * 60)
    print("分类准确率统计：")
    print("=" * 60)
    
    for class_name in label_map.keys():
        total = results[class_name]['total']
        correct = results[class_name]['correct']
        acc = correct / total if total > 0 else 0.0
        print(f"{class_name:12s}: {acc*100:6.2f}% ({correct:4d}/{total:4d})")
    
    # 整体准确率
    overall_total = sum(r['total'] for r in results.values())
    overall_correct = sum(r['correct'] for r in results.values())
    overall_acc = overall_correct / overall_total if overall_total > 0 else 0.0
    
    print("=" * 60)
    print(f"整体准确率：{overall_acc*100:.2f}% ({overall_correct}/{overall_total})")
    print(f"错误样本已保存至：{WRONG_PRED_SAVE_DIR}，共 {wrong_pred_count} 张")
    print("=" * 60)
    
    return overall_acc, results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate ONNX model on test dataset')
    parser.add_argument('--onnx', type=str, 
                       default='/data/yutao1.sun/code/facial-reco/Efficientnet_train/ONNX_models/ONNX_ft_96/best_model.onnx',
                       help='ONNX 模型路径')
    parser.add_argument('--root', type=str,
                       default='/data/yutao1.sun/code/facial-reco/facial-data/emotion-domestic/test',
                       help='测试数据根目录')
    parser.add_argument('--cuda', action='store_true', help='使用 CUDA 进行推理')
    
    args = parser.parse_args()
    
    device = 'cuda' if args.cuda else 'cpu'
    
    print("=" * 60)
    print("ONNX Model Evaluation Script")
    print("=" * 60)
    print(f"ONNX Model: {args.onnx}")
    print(f"Test Data: {args.root}")
    print(f"Device: {device}")
    print("=" * 60)
    
    evaluate(args.onnx, args.root, device)


if __name__ == "__main__":
    main()