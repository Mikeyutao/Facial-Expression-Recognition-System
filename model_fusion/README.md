# 四个 CNN 的表情识别融合

本目录只维护当前四 CNN 原生 PyTorch 训练与完整 ONNX 导出流程，不再维护旧六模型/YOLO/ViT 融合入口。

最终模型固定为**类别平衡 MLP stacking**。等权平均、加权平均、LR、非平衡 MLP 保留为实验对照，不再自动替换最终模型。

完整原理、基模型与数据溯源、训练技巧、十三组对照和结果分析见 [模型Fusion技术文档](<E:/Grade4/Final_design/codes/model_fusion/模型Fusion技术文档.md>)；视频介绍可使用 [约90秒英文讲稿](<E:/Grade4/Final_design/codes/model_fusion/Model_Fusion_90s_Speech_EN.md>)。文档及图表依据现有实验整理，不会重新训练模型。

## 直接运行

在项目根目录 E:\Grade4\Final_design\codes 的 PowerShell 中执行：

~~~powershell
# 正式训练：审计 → 缓存四模型预测 → 融合训练/验证 → 测试 → 完整ONNX导出
.\model_fusion\run_cnn4.ps1 -Device cuda

# 只导出现有完整实验，不重新训练
.\model_fusion\run_cnn4.ps1 -Stage export -RunDir ".\model_fusion\runs\cnn4\20261027_123757_446601_FER2013" -Device cuda

# 小样本流程验证（不会导出为正式模型）
.\model_fusion\run_cnn4.ps1 -Smoke -Device cuda
~~~

默认使用 conda 的 yolo Python，推理批次为 8；每次训练新建北京时间时间戳目录。
当前数据：E:\NUS\semester1\课程\Pattern Recognition Systems\project\datasets（数据集）\FER2013\images_by_split。
基模型权重仍只读外部 Facial-reco 目录，不会修改或删除源数据和源权重。

## 当前模型与流程

四个冻结 .pth CNN：AffectNet ConvNeXt66、Fine-tune96 EfficientNetV2-S、DANN EfficientNetV2-S、RAF85 MobileNetV3-Large。

~~~text
有标签人脸图像 → 四个冻结CNN → 各7维logits → 各自softmax
             → 拼接28维概率并缓存 → 平衡MLP（28→32→7）
~~~

训练集拟合；验证 Macro-F1 决定 MLP 最佳轮次；测试集报告最终融合模型及四个基模型基线。
平衡通过训练损失的逆类别频次权重实现，不改变验证/测试集分布。
详细数据审计、恢复命令、历史指标见 [CNN4运行方案.md](CNN4运行方案.md)。

## ONNX 与 demo 的约定

导出的是**包含四个CNN及融合头的单个自包含模型**，不是输入28维特征的孤立融合头：

| 接口 | 约定 |
|---|---|
| 输入 input | float32，动态 [N,3,224,224]，RGB、ImageNet归一化 |
| 输出 output | float32，动态 [N,7]，原始logits |
| 类别顺序 | Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger |
| 最终softmax | 由demo后端执行一次，ONNX输出端不包含它 |
| 图外步骤 | 人脸检测、对齐、resize、颜色转换与归一化 |

ONNX使用opset 17，适配当前 demo/combined/backend/expression_recognition.py 的 CNN 分支。
当前**仅导出和验证接口，没有修改或集成 frontend_demo.py**。

每次导出保存到本实验 exports/时间戳_balanced_mlp/，包含 best_model.onnx、export_report.json、model_contract.json。
本实验 latest_export.json 指向最近一次验证成功的模型。重复导出不会覆盖旧文件。

当前正式实验已完成导出：约290MB，CPU及真实demo后端数值校验通过。
2026-10-27初次导出时，ORT因cuDNN DLL加载问题仅验证了CPU；2026-10-28完整激活conda yolo后，同一ONNX已通过真实demo后端的GPU推理验证。
历史export_report.json保留初次CPU-only记录，没有回写为GPU通过；详细诊断边界见技术文档第13节。运行GPU推理前应执行conda activate yolo，使环境运行库路径生效。
本次文档整理未安装依赖或改动conda/系统CUDA，也没有集成demo。

## 文件说明

| 文件 | 用途 |
|---|---|
| run_cnn4.ps1 / run_cnn4.py | 唯一启动入口与阶段编排 |
| cnn4_config.json | 数据、权重、批次及训练配置 |
| cnn4_data.py / cnn4_runs.py | 只读数据审计、时间戳实验、缓存与日志 |
| cnn4_runtime.py | 冻结CNN、融合头及.pth推理 |
| cnn4_export.py | 完整ONNX导出、数值与真实demo后端验证 |
| config.py | 标签别名、顺序和归一化常量，无导入副作用 |
| test_cnn4.py | 回归测试 |
| requirements_cnn4.txt | 环境依赖 |

实现细节见 [模型融合开发指南.md](模型融合开发指南.md)。

旧六模型代码已从活动目录移除；历史训练产物、日志和缓存均保留。
清理前源码及文档备份位于 runs/maintenance/20261027_145512_148208/source_before_cleanup.zip。
