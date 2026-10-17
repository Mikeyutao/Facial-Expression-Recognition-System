import os
import torch
import timm
import cv2
import numpy as np
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import torch.nn as nn

# 标签映射，顺序与训练脚本一致
#
# label_map = {
#     'neutral': 0,
#     'happy': 1,
#     'sad': 2,
#     'surprise': 3,
#     'fear': 4,
#     'disgust': 5,
#     'angry': 6
# }

label_map = {
            'Neutral': 0,
            'Happy': 1,
            'Sad': 2,
            'Surprise': 3,
            'Fear': 4,
            'Disgust': 5,
            'Anger': 6
        }


MODEL_NAME = "efficientnet_b0"
DROP_RATE = 0.3
NUM_CLASSES=7
# 错误样本保存目录
WRONG_PRED_SAVE_DIR = "/data/yutao1.sun/code/facial-reco/Efficientnet_train/wrong_pred_2"

# 推理用的transform
infer_transform = Compose([
    Resize(224, 224),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

def load_model(model_path, device):
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)

    
    if 'resnet' in MODEL_NAME.lower():
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(DROP_RATE),
            nn.Linear(in_features, NUM_CLASSES)).cuda()
    
    #print("model structure:", model)
    state_dict = torch.load(model_path, map_location=device)
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model

def infer_image(img_path, device):
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    aug = infer_transform(image=img)
    tensor = aug['image'].unsqueeze(0).to(device)
    return tensor, aug['image']

def evaluate(root_dir, model_path, device):
    model = load_model(model_path, device)
    results = {k: {'correct': 0, 'total': 0} for k in label_map.keys()}
    wrong_pred_count = 0
    # 创建保存目录
    os.makedirs(WRONG_PRED_SAVE_DIR, exist_ok=True)
    
    # 反归一化参数
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    with torch.no_grad():
        for class_name, label in label_map.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"Warning: {class_dir} not found.")
                continue
            img_list = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            for img_name in tqdm(img_list, desc=f"{class_name}"):
                img_path = os.path.join(class_dir, img_name)
                tensor, transformed_img = infer_image(img_path, device)
                if tensor is None:
                    continue
                output = model(tensor)
                pred = output.argmax(1).item()
                results[class_name]['total'] += 1
                if pred == label:
                    results[class_name]['correct'] += 1
                else:
                    # 保存预测错误的样本（模型看到的图）
                    wrong_pred_count += 1
                    if transformed_img is not None:
                        # 获取真实标签和预测标签名称
                        true_label = class_name
                        pred_label = [k for k, v in label_map.items() if v == pred][0]
                        # 将 tensor 转换回 numpy 图像 (HWC 格式，0-255)
                        img_numpy = transformed_img.permute(1, 2, 0).cpu().numpy()
                        # 反归一化
                        img_numpy = img_numpy * std + mean
                        img_numpy = np.clip(img_numpy * 255, 0, 255).astype(np.uint8)
                        # BGR 格式用于 cv2 保存
                        img_bgr = cv2.cvtColor(img_numpy, cv2.COLOR_RGB2BGR)
                        # 在图像上绘制文字
                        cv2.putText(img_bgr, f"True: {true_label}", (10, 30), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        cv2.putText(img_bgr, f"Predict: {pred_label}", (10, 60), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        # 保存图像
                        save_path = os.path.join(WRONG_PRED_SAVE_DIR, f"wrong_pred_{wrong_pred_count}.png")
                        cv2.imwrite(save_path, img_bgr)
    print("\n分类准确率统计：")
    for class_name in label_map.keys():
        total = results[class_name]['total']
        correct = results[class_name]['correct']
        acc = correct / total if total > 0 else 0.0
        print(f"{class_name:10s}: {acc*100:.2f}% ({correct}/{total})")
    overall_total = sum(r['total'] for r in results.values())
    overall_correct = sum(r['correct'] for r in results.values())
    overall_acc = overall_correct / overall_total if overall_total > 0 else 0.0
    print(f"\n整体准确率：{overall_acc*100:.2f}% ({overall_correct}/{overall_total})")
    print(f"\n错误样本已保存至：{WRONG_PRED_SAVE_DIR}，共 {wrong_pred_count} 张")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str,default='/data/yutao1.sun/code/facial-reco/facial-data/emotion-domestic/train', help='数据根目录')
    parser.add_argument('--model', type=str, default="/data/yutao1.sun/code/facial-reco/Efficientnet_train/runs/20260311-184405(65.8%)/models/best_model.pth", help='模型路径')
    parser.add_argument('--cpu', action='store_true', help='强制使用CPU进行推理')
    parser.add_argument('--gpu', type=int, default=None, help='指定GPU编号，如0、1等')
    args = parser.parse_args()
    if args.cpu:
        device = torch.device('cpu')
    elif args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        device = torch.device('cuda:0')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    evaluate(args.root, args.model, device)
