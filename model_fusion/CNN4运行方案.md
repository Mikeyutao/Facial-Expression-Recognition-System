# CNN4 融合运行方案

更新日期：2026-10-27。当前唯一正式方案为四个冻结 CNN + 类别平衡 MLP，训练后可导出完整 ONNX。
历史实验不重写；新的训练和导出各有独立时间戳目录。

2026-10-29补充：完整实现说明与结果分析见 [模型Fusion技术文档](<E:/Grade4/Final_design/codes/model_fusion/模型Fusion技术文档.md>)，英文视频介绍见 [约90秒讲稿](<E:/Grade4/Final_design/codes/model_fusion/Model_Fusion_90s_Speech_EN.md>)；下文GPU状态已补充后续验证结果。

## 1. 直接运行

在项目根目录 E:\Grade4\Final_design\codes 执行：

~~~powershell
# 路径检查、四模型加载和batch=2推理检查
.\model_fusion\run_cnn4.ps1 -Stage check -Device cuda

# 正式全流程；默认batch=8，完成测试后自动导出ONNX
.\model_fusion\run_cnn4.ps1 -Device cuda

# 只训练和评估，不自动导出
.\model_fusion\run_cnn4.ps1 -Device cuda -SkipExport

# 每类每划分8张的小样本验证，不是正式结果，也不会自动导出
.\model_fusion\run_cnn4.ps1 -Smoke -Device cuda
~~~

实际解释器：C:\Users\hp\.conda\envs\yolo\python.exe。CUDA不可用时显式请求cuda会报错，而非静默转CPU。
不指定Device时自动选择可用设备。数据扫描/哈希主要使用CPU和磁盘，CNN提取及MLP训练使用所选设备，LR/权重优化使用CPU。
ONNX追踪导出固定在CPU进行，CPU验证始终执行；请求cuda时另外验证ORT的真实CUDA激活与数值一致性。

本机batch=32曾出现原生进程退出，未定位原因；默认调整为已通过流程验证的8。
若脚本执行策略阻止ps1，可以直接运行：

~~~powershell
& "C:\Users\hp\.conda\envs\yolo\python.exe" -u .\model_fusion\run_cnn4.py --device cuda
~~~

## 2. 数据路径与用途

配置 cnn4_config.json 中：

- dataset_root：E:/NUS/semester1/课程/Pattern Recognition Systems/project/datasets（数据集）
- dataset：FER2013/images_by_split
- weights_root：E:/NUS/semester1/课程/Pattern Recognition Systems/project/Facial-reco

| FER2013划分 | 原始数量 | 用途 |
|---|---:|---|
| train | 28,709 | 拟合融合候选 |
| val | 3,589 | MLP最佳轮次与对照比较 |
| test | 3,589 | 最终冻结模型的独立评估 |

20261027_123757_446601_FER2013 实验过滤后分别为26,912、3,508、3,557张；实际数量以每次 data_audit.json 为准。
这是经过重复/标签冲突过滤的本地评估协议，不能直接与未过滤的官方测试集分数等同。

数据审计会扫描AffectNet_2026、emotion-domestic、RAF-DB，按来源文件名、文件内容和解码像素排除明确重叠；
融合内部重复优先保留test，其次val，最后train。标签冲突重复排除，图片本身不删除。
同一原始照片的多脸crop按来源分组，保守规则可能排除同图不同表情的合法人脸。
对不同裁剪、重编码、未知身份仍不能证明完全无泄漏。Smoke仅做来源文件名参考排除，不能用于正式报告。
参考图片不可读时停止，避免在排除索引不完整时继续。

FER2013通常为48×48灰度图，放大到224不恢复细节。当前MMAFEDB抽样也为48×48，不应当作高分辨率替代。
未来更换数据时必须保留真实基模型训练数据的排除路径，并重新核验标签与裁剪方式。

## 3. 四个基模型

统一类别顺序：Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger。

以下路径相对于weights_root：

| ID | Backbone | 来源 | 权重 |
|---|---|---|---|
| affectnet66 | convnext_tiny | AffectNet | Efficientnet_train/runs/20260311-175736(66)/models/best_model.pth |
| finetune96 | tf_efficientnetv2_s | AffectNet→Domestic微调 | Efficientnet_train/runs/20260313-173452_ft_domestic_96/models/best_model.pth |
| dann | tf_efficientnetv2_s | AffectNet与Domestic域对抗 | Efficientnet_train/runs/20260415-184053_domain_adaption/models/best_model.pth |
| raf85 | mobilenetv3_large_100 | RAF-DB | Efficientnet_train/runs/20260112-152619_85%/models/best_model.pth |

训练融合时基模型全程eval、关闭梯度，一次一个模型提取预测；DANN只加载backbone分类分支。
严格校验参数名和形状，不导入有训练副作用的外部脚本，不下载预训练权重。
预处理为RGB→OpenCV INTER_LINEAR resize 224→除以255→ImageNet mean/std→NCHW FP32。

## 4. 融合训练与最终模型

~~~text
图像 → 四个冻结.pth → 四组7维logits → 各自softmax
     → [N,28]概率特征与[N]标签缓存 → 平衡MLP
~~~

最终MLP为28→Linear(32)→GELU→Dropout(0.3)→Linear(7)，AdamW，学习率0.001，weight_decay=0.001；
最多100轮，每批256个元特征，验证Macro-F1连续12轮无明显提升则早停，保存验证Macro-F1最优轮次。
类别权重为 N/(7×该类训练样本数)，只作用于训练交叉熵，不使用额外的平衡采样。
推理时关闭Dropout，类别权重不会成为额外推理运算。

保留13个候选配置作对照：等权平均1个、加权平均2个、LR四种C各自然/平衡共8个、MLP自然/平衡2个。
**新的正式流程固定平衡MLP为best_fusion.pth，不再让对照方法自动替换最终模型。**
validation_report.json 同时记录selected与comparison_best；两者不一定相同。
MLP的轮次仍仅按验证Macro-F1选择，测试集不参与训练、早停或对照选型。
lr_C仍为0.01、0.1、1、10；stack_lr.pth仅用于保留最优LR对照。

这是冻结预训练基模型后的holdout stacking/blending，不是每折重训CNN的OOF stacking。
如果未来对基模型做目标域微调，必须重新安排独立元训练划分或OOF预测，不能直接复用基模型拟合样本的输出当独立元特征。

## 5. 实验、日志与恢复

~~~text
model_fusion/runs/cnn4/
├── 时间戳_FER2013/
│   ├── config.snapshot.json / config.resolved.json / training_config.json
│   ├── environment.json / models.json / run_info.json
│   ├── logs/                     # 控制台、异常、逐次配置
│   ├── candidates/ / histories/   # 13个候选和MLP逐轮指标
│   ├── predictions/              # 各CNN logits及28维概率副本
│   ├── *.manifest.json / data_audit.json / excluded.json
│   ├── best_fusion.pth / stack_lr.pth
│   ├── validation_report.json / test_report.json / test_confusion.png
│   ├── latest_export.json        # 最近一次成功导出的路径
│   └── exports/时间戳_balanced_mlp/
│       ├── best_model.onnx
│       ├── export_report.json
│       └── model_contract.json
├── latest_FER2013.json
└── _cache/                       # 哈希及按签名区分的CNN预测共享缓存
~~~

时间戳为北京时间UTC+8，包含微秒并有冲突保护。每次完整训练新建目录；重复导出也新建子目录。
原MMAFEDB平铺产物、旧smoke实验、runs/meta和旧预测缓存均保留，不迁移、不覆盖。
相同模型/样本/预处理的预测可复用，切换数据或权重后签名不匹配时不会混用。

~~~powershell
.\model_fusion\run_cnn4.ps1 -Stage prepare
.\model_fusion\run_cnn4.ps1 -Stage extract -Device cuda
.\model_fusion\run_cnn4.ps1 -Stage train -Device cuda
.\model_fusion\run_cnn4.ps1 -Stage evaluate
.\model_fusion\run_cnn4.ps1 -Stage export -Device cuda
~~~

prepare新建实验，其余默认续接最近同数据集/同模式实验。给阶段命令加-RunDir可精确续接，默认读取该实验配置快照。
对已训练实验再次train，会复制输入到新实验后重新训练，不覆盖旧模型。train阶段本身不导出，需随后evaluate和export。
异常/中断进入run_info和日志；原生进程结束来不及记状态时，下次续接会检测并标aborted。

## 6. ONNX导出及demo接口

只导出现有完整训练实验：

~~~powershell
.\model_fusion\run_cnn4.ps1 -Stage export -RunDir ".\model_fusion\runs\cnn4\20261027_123757_446601_FER2013" -Device cuda
~~~

以 emotion_recognition/Backbone_train/export_onnx.py 的torch.onnx.export→结构检查→ORT推理→数值对照为基础。
为支持ConvNeXt LayerNorm和MLP GELU，使用opset 17；不做未经验证的简化或FP16量化。
导出包含四份CNN权重与平衡MLP，运行ONNX本身不再依赖外部.pth或Facial-reco路径。
Smoke或非平衡/非MLP最终头会拒绝正式导出，导出不会暗中重新训练或替换模型。

- 输入input：float32，动态[N,3,224,224]，RGB，已经完成ImageNet归一化。
- 输出output：float32，动态[N,7]，原始融合logits。
- 标签顺序固定为Neutral,Happy,Sad,Surprise,Fear,Disgust,Anger。
- ONNX内部对每个CNN输出softmax再拼接，但**不对最后MLP输出softmax**。
- demo的CNN分支已经做输入预处理和最终softmax，因此不能把概率当logits再送进去。
- 人脸检测/对齐仍由demo上游负责；本次不改前端菜单，不集成、不启动演示UI。

导出校验包括onnx.checker、CPU batch=1/2随机输入、真实验证人脸batch=1/2/7、
与PyTorch及顺序融合输出的数值比较，以及实际demo后端predict_expression的BGR预处理/标签/概率检查。
请求CUDA时额外检查实际providers和数值；CUDA不可激活将明确记录unavailable，不能把CPU回退描述为GPU成功。
CUDA数值不一致会使导出失败。只有验证成功才发布best_model.onnx及latest_export.json；
失败产物标为pending，报告保留failed，不覆盖之前成功的导出。

## 7. 历史结果与边界

本次完整导出：本实验 exports/20261027_150249_340431_balanced_mlp/best_model.onnx，289,580,302字节（约290MB）。
CPU随机/真实人脸对照最大logits误差约4.77e-6，最大概率误差约7.75e-7；实际demo后端验证通过。
2026-10-27初次导出时，ORT 1.22.0因cuDNN DLL加载问题仅激活CPUExecutionProvider，历史导出报告仍保留该状态。
2026-10-28完整激活conda yolo后，同一ONNX已通过真实demo后端的GPU推理；进一步算子分析也确认卷积在CUDA执行。
因此当前是CPU与GPU均有实际推理验证，但不能将后续临时诊断误称为初次导出报告的内容。GPU运行前应执行conda activate yolo；仅直接调用环境python.exe不保证DLL路径完整。
详细设置、延迟测量限制与历史状态区别见技术文档第13节。本次文档整理不安装依赖、不改动conda/系统CUDA。

20261027_123757_446601_FER2013：验证胜出平衡MLP，测试Accuracy=59.04%、Macro-F1=52.11%、Macro-Recall=57.55%。
这个模型是本次正式导出的来源，没有重新挑测试集上的最优候选。

旧MMAFEDB完整实验的指标与报告仍原位保留；不同数据集分数不宜直接排名。
源域85%/96%不代表跨域同等精度。平衡MLP可能提高少数类指标而牺牲总体Accuracy，不能保证对未知数据集泛化。
更多接口与维护约束见[模型融合开发指南.md](模型融合开发指南.md)。
