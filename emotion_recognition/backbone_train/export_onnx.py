#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将训练好的 PyTorch 模型导出为 ONNX 格式
"""

import os
import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import timm
import onnx
import onnxruntime as ort
import numpy as np
from datetime import datetime

# ==================== 配置 ====================
# 与训练脚本保持一致的配置
IMAGE_SIZE = 224
NUM_CLASSES = 7
MODEL_NAME = "mobilenetv3_large_100"
DROP_RATE = 0.5

# 输出路径默认为仓库内的模型目录；输入 checkpoint 必须通过命令行指定。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ONNX_DIR = PROJECT_ROOT / "emotion_recognition" / "ONNX_models" / "RAF_DB_85"

# ONNX 导出配置
OPSET_VERSION = 11
DO_SIMPLIFY = False  # 是否使用 onnx-simplifier 优化模型


def create_model():
    """
    创建与训练时一致的模型结构
    """
    print(f"Creating model: {MODEL_NAME}")
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_rate=DROP_RATE
    )
    return model


def load_weights(model, checkpoint_path):
    """
    加载训练好的模型权重
    """
    print(f"Loading weights from: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 处理不同的权重保存格式
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # 移除可能存在的 'module.' 前缀（DDP 训练时会有）
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    
    model.load_state_dict(new_state_dict)
    print("Weights loaded successfully!")
    return model


def export_to_onnx(model, output_path, input_size=(1, 3, IMAGE_SIZE, IMAGE_SIZE)):
    """
    导出模型为 ONNX 格式
    """
    model.eval()
    
    # 创建示例输入
    dummy_input = torch.randn(input_size, requires_grad=True)
    
    # 导出配置
    input_names = ['input']
    output_names = ['output']
    
    # 动态轴配置（支持动态 batch size）
    dynamic_axes = {
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
    
    print(f"Exporting to ONNX (opset {OPSET_VERSION})...")
    print(f"Input shape: {input_size}")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f"ONNX model saved to: {output_path}")
    return output_path


def verify_onnx(onnx_path):
    """
    验证 ONNX 模型是否正确
    """
    print("\nVerifying ONNX model...")
    
    # 检查模型结构
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model structure is valid")
    
    # 测试推理
    print("\nTesting ONNX inference...")
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    # 创建测试输入
    test_input = np.random.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
    
    # 运行推理
    outputs = session.run([output_name], {input_name: test_input})
    
    print(f"✓ ONNX inference successful")
    print(f"  Input shape: {test_input.shape}")
    print(f"  Output shape: {outputs[0].shape}")
    print(f"  Output (first 5 values): {outputs[0][0][:5]}")
    
    return True


def simplify_onnx(onnx_path):
    """
    使用 onnx-simplifier 优化模型（可选）
    """
    if not DO_SIMPLIFY:
        return onnx_path
    
    try:
        import onnxsim
        print("\nSimplifying ONNX model...")
        
        onnx_model = onnx.load(onnx_path)
        model_simp, check = onnxsim.simplify(onnx_model)
        
        if check:
            # 保存简化后的模型
            base, ext = os.path.splitext(onnx_path)
            simplified_path = f"{base}_simplified{ext}"
            onnx.save(model_simp, simplified_path)
            print(f"✓ Simplified model saved to: {simplified_path}")
            return simplified_path
        else:
            print("✗ Model simplification failed, using original model")
            return onnx_path
            
    except ImportError:
        print("⚠ onnx-simplifier not installed, skipping simplification")
        print("  Install with: pip install onnx-simplifier")
        return onnx_path
    except Exception as e:
        print(f"⚠ Model simplification error: {e}")
        return onnx_path


def compare_pytorch_onnx(model, onnx_path):
    """
    比较 PyTorch 和 ONNX 的推理结果（可选验证）
    """
    print("\nComparing PyTorch and ONNX outputs...")
    
    model.eval()
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    # 创建测试输入
    test_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    test_input_np = test_input.numpy().astype(np.float32)
    
    # PyTorch 推理
    with torch.no_grad():
        pytorch_output = model(test_input).numpy()
    
    # ONNX 推理
    onnx_output = session.run([output_name], {input_name: test_input_np})[0]
    
    # 计算差异
    diff = np.abs(pytorch_output - onnx_output).max()
    print(f"  Max difference: {diff:.6f}")
    
    if diff < 1e-4:
        print("✓ PyTorch and ONNX outputs match!")
    else:
        print("⚠ Noticeable difference between PyTorch and ONNX outputs")
    
    return diff


def main():
    parser = argparse.ArgumentParser(description="Export a trained PyTorch classifier to ONNX")
    parser.add_argument("model_path", help="Path to the trained .pth checkpoint")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ONNX_DIR),
        help="Directory for the exported ONNX model",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PyTorch to ONNX Export Script")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    model_path = str(Path(args.model_path).expanduser().resolve())
    print(f"Using model path from command line: {model_path}")
    
    # 检查输入模型路径
    if not os.path.exists(model_path):
        print(f"\n⚠ Warning: Model path does not exist: {model_path}")
        print("Run the script with a valid checkpoint path.")
        sys.exit(1)
    
    # 创建模型
    model = create_model()
    
    # 加载权重
    model = load_weights(model, model_path)
    
    # 生成输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = os.path.basename(model_path).replace('.pth', '')
    output_onnx_path = str(output_dir / f"{model_name}.onnx")
    
    # 导出 ONNX
    export_to_onnx(model, output_onnx_path)
    
    # 验证 ONNX
    verify_onnx(output_onnx_path)
    
    # 简化 ONNX（可选）
    simplified_path = simplify_onnx(output_onnx_path)
    
    # 比较 PyTorch 和 ONNX 输出（可选）
    compare_pytorch_onnx(model, simplified_path if os.path.exists(simplified_path) else output_onnx_path)
    
    print("\n" + "=" * 60)
    print("Export completed!")
    print(f"Original ONNX: {output_onnx_path}")
    if os.path.exists(simplified_path) and simplified_path != output_onnx_path:
        print(f"Simplified ONNX: {simplified_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
