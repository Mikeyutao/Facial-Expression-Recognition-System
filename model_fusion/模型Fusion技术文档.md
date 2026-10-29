# 四 CNN 模型融合技术文档：冻结基模型、类别平衡 MLP 与 ONNX 部署

编写日期：2026-10-29（北京时间）  
适用代码：E:\Grade4\Final_design\codes\model_fusion  
主实验：20261027_123757_446601_FER2013

## 摘要

本项目将四个已经训练完成、来源与架构不同的 CNN 作为冻结专家，在独立的目标数据集上学习一个轻量级融合器。四个 CNN 分别提供七维分类 logits，经各自 softmax 后，按固定顺序拼接为二十八维概率特征；类别平衡 MLP 再将该特征映射为七类表情输出。融合训练不更新任何基模型参数。

技术路线属于输出级/决策级 late fusion，更具体地说，是冻结预训练基模型后的 holdout stacking / blending。它不是不同 CNN 参数的平均，不是中间视觉特征融合，不是每折重训 CNN 的 OOF stacking，也不是知识蒸馏。

在经过审计过滤的 FER2013 测试集上，最终模型 Accuracy 为 59.04%，Macro-F1 为 52.11%，Macro-Recall 为 57.55%；相对同一测试集最强单模型 DANN，准确率提高 5.93 个百分点。整个四 CNN 与 MLP 已打包为一个自包含 ONNX，保持现有 demo 的图像输入与 logits 输出接口。

本文区分三类证据：

- **可直接复核的实现与主实验结果**：来自当前源代码、配置、数据审计、验证/测试报告和训练历史。
- **补充诊断结果**：来自 2026-10-28 的 GPU 会话验证，以及前期源域抽样、降采样对照；不是主实验的新增全量评测。
- **解释与未来建议**：明确标为推断或待验证方案，不冒充已完成的优化或消融实验。

## 1. 任务、动机与融合思路

### 1.1 任务定义

输入一张已裁剪的人脸图像，输出七类表情之一及各类概率。类别索引固定为：

~~~text
0 Neutral
1 Happy
2 Sad
3 Surprise
4 Fear
5 Disgust
6 Anger
~~~

标签是静态人脸图像的表情分类，不应直接解释为对个体真实心理状态的可靠测量。四个模型训练时均使用上述七类顺序；文件夹名称通过别名表统一，而不是按字母顺序直接分配索引。

### 1.2 为什么不只使用单模型

不同训练数据、骨干网络和训练目标，可能产生不同的错误模式。融合的目标不是机械地“增加模型数量”，而是从它们对同一张图像的完整预测分布中，学习可利用的互补信息。

本项目保留三种 CNN 架构：ConvNeXt-Tiny、EfficientNetV2-S、MobileNetV3-Large，以及独立训练、微调和域对抗等训练经历。ConvNeXt 仍是 CNN，并非 ViT。

四个模型并不对应四个完全独立的数据源：Fine-tune 与 DANN 都涉及 AffectNet 和本地 Domestic，因此错误仍可能高度相关。架构差异和训练经历只是选择理由，是否互补必须通过目标域验证，而非由命名推断。

### 1.3 为什么从概率 stacking 开始

只保留 top-1 类别，会丢弃第二、第三候选类别及置信分布。二十八维概率特征则保留四个模型对七类的完整意见，输入规模小，容易缓存，也便于比较线性与非线性融合方法。

各模型先分别 softmax，可以避免直接把不同骨干的原始 logit 数值相加。但这只是统一值域和归一化约束，**不等于概率已经校准**：过度自信、温度差异和类别偏置仍可能存在。当前流程未执行温度校准、向量校准或额外的 StandardScaler。

## 2. 基模型与数据集来源

### 2.1 四份真实权重

权重来自用户已有的本地模型库，不是从公开模型仓库临时下载：

~~~text
E:\NUS\semester1\课程\Pattern Recognition Systems\project\Facial-reco
~~~

| 模型 ID | timm 骨干名称 | 已记录的训练来源 | 实际权重文件 |
|---|---|---|---|
| affectnet66 | convnext_tiny | AffectNet 独立训练 | [原始 .pth](<E:/NUS/semester1/课程/Pattern Recognition Systems/project/Facial-reco/Efficientnet_train/runs/20260311-175736(66)/models/best_model.pth>) |
| finetune96 | tf_efficientnetv2_s | AffectNet → Domestic 微调 | [原始 .pth](<E:/NUS/semester1/课程/Pattern Recognition Systems/project/Facial-reco/Efficientnet_train/runs/20260313-173452_ft_domestic_96/models/best_model.pth>) |
| dann | tf_efficientnetv2_s | AffectNet + Domestic 域对抗 | [原始 .pth](<E:/NUS/semester1/课程/Pattern Recognition Systems/project/Facial-reco/Efficientnet_train/runs/20260415-184053_domain_adaption/models/best_model.pth>) |
| raf85 | mobilenetv3_large_100 | RAF-DB 训练 | [原始 .pth](<E:/NUS/semester1/课程/Pattern Recognition Systems/project/Facial-reco/Efficientnet_train/runs/20260112-152619_85%/models/best_model.pth>) |

加载规则：

1. 用 timm 创建相同架构、七分类输出的网络，加载阶段不下载 ImageNet 权重。
2. 通过参数名、张量形状和 strict=True 检查 state_dict。
3. 去掉分布式训练产生的 module. 前缀。
4. 若为训练 checkpoint，读取保存的模型/EMA 参数；不在融合阶段重新执行 EMA 更新。
5. DANN 仅保留 backbone.* 分类网络参数，移除域判别器分支。
6. 基模型权重 SHA-256 与保存元数据一致才允许部署导出或 .pth 推理。

原始训练状态与本次融合状态必须区分：当前模块只读这些最佳权重，并没有重新训练四个 CNN。66、96、85 等名称是历史源域实验的标识，不是 FER2013 测试准确率，也不是本次重新证明的独立测试结果。

### 2.2 AffectNet 与本地 AffectNet_2026

AffectNet 是面向自然环境表情与情感分析的公开研究数据集，包含互联网采集图像及人工标注。[AffectNet 原始论文](https://arxiv.org/abs/1708.03985)

项目使用本地 AffectNet_2026 目录，其训练日志记录：

- 训练图像 117,068 张。
- 验证图像 3,500 张。
- 七分类任务。

AffectNet_2026 是本地数据组织名称，不应据此声称它是官方新发布的“2026 版”数据集。原始公开数据规模、任务和当前本地子集不能直接等同。

### 2.3 Emotion-Domestic 的溯源边界

本地 emotion-domestic 被用于 Fine-tune 和 DANN：

- 训练日志记录 49,601 张训练图像。
- Fine-tune 日志将 5,000 张的 emotion-domestic/test 用作验证。
- DANN 日志将 emotion-domestic/val 用作目标域验证。

已检查的代码库说明未提供足以核实的原发布者、下载链接、标注流程及授权元数据。因此本文只将其称为“本地 Emotion-Domestic 数据”，不推断它必然代表某个国家、族群或特定采集条件。

这个历史 test 已参与微调过程中的验证/选型，不能仅凭目录名再视为未参与选型的独立测试证据。当前本地包的目录组织与历史日志命名也存在差异，后续需要补齐转换与划分记录。

### 2.4 RAF-DB 与本地 train_new

RAF-DB 是真实环境表情数据集，其原始工作采用可靠众包标注并研究基本与复合表情。[RAF-DB 原始论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html)

RAF85 的训练日志记录：

- 输入路径为 RAF-DB/train_new，14,871 张。
- 验证路径为 RAF-DB/val，3,068 张。

这些是本地预处理/重组目录的训练记录，不自动等同于官方原始划分。现有来源信息不足以从数量推断 train_new 的全部扩充步骤。本项目也没有把本地 RAF-DB/test 作为新融合测试集；全部可见 RAF 数据反而被纳入基模型数据的排除参考集。

### 2.5 Fine-tune 和 DANN 的具体含义

Fine-tune 的原日志表明，它从另一份 AffectNet EfficientNetV2-S 65.8% 权重初始化，再在 Domestic 上微调。它不是从当前 ConvNeXt66 权重初始化，两者架构不同。

DANN 的当前原训练代码使用梯度反转与域判别损失，但还同时计算源域与目标域分类损失：

~~~text
loss = source_classification_loss
     + target_classification_loss
     + lambda_domain × domain_classification_loss
~~~

梯度反转使骨干学习到有利于分类、但不易暴露域来源的表示；域判别器本身仍按正常方向优化。由于这里使用了目标域表情标签，这份项目实现属于**带目标标签的监督式域对抗训练**，不能写成原始 DANN 论文所讨论的无监督目标域适应实验。[DANN 原始方法](https://www.jmlr.org/beta/papers/v17/15-239.html)

该模型适应的是 AffectNet 与 Domestic，不是 FER2013。拥有 DANN 训练经历，不代表自动适应任何未知第三域。

### 2.6 当前融合数据集：FER2013

当前训练根路径为：

~~~text
E:\NUS\semester1\课程\Pattern Recognition Systems\project\datasets（数据集）\FER2013\images_by_split
~~~

FER2013 来自 2013 年表情识别挑战；本地包已转换为 train/val/test 的分类文件夹。[原始挑战报告](https://arxiv.org/abs/1307.0414)，[挑战数据入口](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)

本地图像主要为 48×48 灰度人脸。程序将灰度扩展为 RGB 三通道并放大到 224×224；这满足模型输入形状，却不会恢复原图不存在的细节。未根据原始像素 CSV 重新核验本地图片与官方每一行的对应关系，因此本文使用“本地过滤 FER2013 协议”，不声称重新认证了官方划分。

| 划分 | 扫描原始数量 | 审计后保留 | 排除数量 | 任务 |
|---|---:|---:|---:|---|
| train | 28,709 | 26,912 | 1,797 | 拟合融合器 |
| val | 3,589 | 3,508 | 81 | 选方法/最佳轮次、早停 |
| test | 3,589 | 3,557 | 32 | 冻结后最终评估 |
| 合计 | 35,887 | 33,977 | 1,910 | 不合并重新随机划分 |

基模型数据的参考审计覆盖 242,709 张本地图片。本次排除原因为 label_conflict 160 张、duplicate_or_shared_source 1,750 张；报告没有列出新增的 base_dataset_overlap 排除项，不能把 1,910 张全部解释为与基模型训练数据重叠。

### 2.7 审计后的类别分布与训练权重

最后一列是平衡 MLP 的训练损失权重，不是采样概率，也不修改验证或测试集。

| 索引 / 类别 | train | val | test | 训练权重约值 |
|---|---:|---:|---:|---:|
| 0 / Neutral | 4,822 | 599 | 625 | 0.797 |
| 1 / Happy | 7,030 | 888 | 876 | 0.547 |
| 2 / Sad | 4,677 | 646 | 589 | 0.822 |
| 3 / Surprise | 2,460 | 381 | 407 | 1.563 |
| 4 / Fear | 3,797 | 484 | 521 | 1.013 |
| 5 / Disgust | 350 | 53 | 55 | 10.984 |
| 6 / Anger | 3,776 | 457 | 484 | 1.018 |

Happy 与 Disgust 的训练数量相差约 20.09 倍。这里的类别失衡是采用 class-balanced loss 的直接动机之一。

### 2.8 历史融合数据：MMAFEDB

最早完整融合实验读取同一数据根目录下的 MMAFEDB，而非当前 FER2013。公开可查的发布入口为 [MMA Facial Expression / Kaggle](https://www.kaggle.com/datasets/mahmoudima/mma-facial-expression)。本地目录没有保留足够的下载版本、转换脚本与发布页元数据，因此不能仅凭名称保证本地包逐文件对应某个公开版本，也不据此断言其全部原始图像来自哪些其它数据集。

历史扫描数量为 train=92,968、val=17,356、test=17,356；清洗后为 66,699、14,583、14,879。它只用于本文的历史结果对照，当前默认训练入口已切换 FER2013。MMAFEDB 与 FER2013 之间也不能未经核验就假设逐图完全独立，不能把两个包拼起来后直接随机划分来证明跨数据集泛化。

## 3. 数据审计与防泄漏设计

相关实现：[cnn4_data.py](<E:/Grade4/Final_design/codes/model_fusion/cnn4_data.py>)；主证据：[data_audit.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/data_audit.json>)。

### 3.1 三类重复标识

- **来源文件名键**：对已知 MMAFEDB/ExpW 命名模式去掉行号与表情前缀，尽量把同一原始照片的多脸 crop 关联起来。
- **文件 SHA-256**：检测文件字节完全相同但路径不同的图片。
- **解码像素 SHA-256**：将图像解码为 RGB，再对尺寸与像素计算哈希，可识别编码/元数据不同但解码像素完全相同的情况。

文件名规则不是人脸身份识别；像素哈希也不是感知哈希。不同裁剪、缩放、重新有损压缩和未知身份，仍可能逃过这些检查。

### 3.2 冲突、重复与排除顺序

程序按 test、val、train 的固定优先级处理清单，同一内容或来源不在多个融合划分重复保留。相同来源/内容却有不同类别标签时采取保守排除。

“标签冲突”不一定等于错标：同一张原始照片可能包含真实表情不同的多个人脸，来源分组会把它们保守地一起考虑。这项规则减少已知泄漏风险，也可能损失合法数据。

基模型排除目录不存在、参考图片无法读取、或过滤后类别覆盖不足时，正式 prepare 会停止，避免在明显不完整的条件下继续。

### 3.3 对测试集使用的准确描述

测试图像/标签不参与融合参数拟合、早停或候选方法选择；但是**数据审计会读取测试集类别标签，用于发现跨划分重复的标签冲突**，并按预定义规则删除冲突/重复样本。

因此可以称其为过滤后保留的 held-out 评估，不能声称“测试标签在整个工程中完全没有被访问”。当前协议也不应与原始未过滤官方测试分数直接比较。正式对外报告时应冻结清洗规则、完整披露排除清单，并考虑同时保留不可变的原始评测协议。

### 3.4 Smoke 的边界

Smoke 默认每类每划分抽八张，用于检查路径、模型和代码能否跑通。其参考集只做来源文件名排除，没有对全部基模型参考图像做完整内容哈希；Smoke 分数不能作为论文或项目效果结论，也不能导出为正式部署模型。

原始图片始终只读；“排除”是从本实验清单中排除，不是删除磁盘数据。

## 4. 统一预处理与冻结基模型

相关实现：[cnn4_runtime.py](<E:/Grade4/Final_design/codes/model_fusion/cnn4_runtime.py>)。

统一预处理：

1. 将图像解码并转换为 RGB；灰度图扩展为三个通道。
2. OpenCV INTER_LINEAR resize 到 224×224。
3. 转 FP32 并除以 255。
4. 按 ImageNet 的 mean=(0.485,0.456,0.406)、std=(0.229,0.224,0.225) 标准化。
5. HWC 转 CHW，批量后为 [B,3,224,224]。

~~~text
normalized_pixel[channel] =
    (RGB_pixel[channel] / 255 − mean[channel]) / std[channel]
~~~

这是复现已保存 CNN 验证预处理的选择，不是把 CNN 迁移为新的输入规范。融合提取阶段没有随机翻转、颜色扰动或重新做人脸检测；它直接读取已经准备好的分类图片。

冻结由两部分共同保证：

- requires_grad_(False) 与 torch.inference_mode()：不建立基模型反向传播图。
- eval()：关闭 Dropout，并使 BatchNorm 使用已有运行统计，而不是在目标域悄悄更新。

在单个 CNN 提取结束后释放其 GPU 网络资源。训练时仅加载一个 CNN 逐个处理 train/val；所有四个 CNN 不需要同时驻留 GPU。

## 5. 从图像到元特征：训练与推理必须分清

### 5.1 数学定义

设四个冻结模型为 f₁…f₄，每个输出七维 logits：

~~~text
z_k = f_k(image),   z_k ∈ R^7

p_k,c = exp(z_k,c − max_j z_k,j)
        / Σ_j exp(z_k,j − max_j z_k,j)

x = concatenate(p_1, p_2, p_3, p_4),   x ∈ R^28
~~~

减去最大 logit 是 softmax 的数值稳定处理，不改变理论概率。模型顺序固定为：

~~~text
affectnet66 → finetune96 → dann → raf85
~~~

于是四块特征分别为 x[0:7]、x[7:14]、x[14:21]、x[21:28]。每块概率非负且总和为一。二十八维是输入特征数，不是可训练参数数；由于每块存在求和约束，二十八个数也不是完全独立的自由度。

### 5.2 实际训练管线：离线缓存

~~~text
目标域训练/验证图像
  ├─ 冻结 AffectNet ConvNeXt ── 七维logits ── softmax ─┐
  ├─ 冻结 Fine-tune EfficientNet ─ 七维logits ─ softmax ┤
  ├─ 冻结 DANN EfficientNet ── 七维logits ── softmax ───┤
  └─ 冻结 RAF MobileNet ─── 七维logits ─── softmax ─────┘
                              ↓
                       拼接 [N,28] 概率特征
                              ↓
                  用标签 y 拟合融合头，CNN不更新
~~~

保存两级产物：

- 每个模型的 [N,7] 原始 logits，例如 predictions/train.affectnet66.npz。
- 组合特征文件，例如 predictions/train.npz，保存 X、y、样本路径、模型 ID 顺序和签名。

主实验训练元数据为 X_train=[26912,28]、y_train=[26912]；验证为 [3508,28]，测试为 [3557,28]。单独的训练 X 以 FP32 保存，未压缩数值量约 2.87 MiB，因此可以一次放入 GPU 训练 MLP。

每一轮 MLP 只反复读取这些小型特征，不再重复推理全部训练图片。精确重用只发生在数据、模型和预处理签名仍匹配时。

### 5.3 在线推理与训练缓存不同

部署时输入新的人脸图像，必须现场运行四个 CNN，现场构造二十八维特征，再运行 MLP。不读取训练图片、真实标签或预测缓存。

离线缓存只是训练加速方案，不是部署时的查表方法，也不能因为已缓存训练数据就跳过新图像的 CNN 推理。

## 6. 对照方法与为什么选择 MLP

相关实现：[run_cnn4.py](<E:/Grade4/Final_design/codes/model_fusion/run_cnn4.py>)。四个单模型另作基线，不算入十三个融合候选。

| 方法 | 配置数量 | 实现与作用 |
|---|---:|---|
| Soft voting | 1 | 四个七维概率按 1/4 等权平均，无训练参数 |
| Weighted average | 2 | 学四个非负、和为一的全局权重；自然/类别平衡 NLL |
| Logistic Regression stacking | 8 | C=0.01、0.1、1、10，各自自然/平衡 |
| MLP stacking | 2 | 相同网络，自然损失与类别平衡损失 |
| 合计 | 13 | 并非十三种不同网络架构 |

### 6.1 加权平均

概率为 Σ_k w_k p_k，约束 w_k≥0、Σ_k w_k=1。使用 SciPy SLSQP 在训练集优化 NLL，maxiter=500、ftol=1e-10。

同一个 w_k 对所有类别共享，因此其表达能力受限；类别平衡版本只是改变训练 NLL 的样本权重，不会产生逐图动态专家路由。

### 6.2 多分类 LR stacking

对二十八维特征进行七分类线性 softmax，使用 scikit-learn LogisticRegression 的 L-BFGS 求解，max_iter=3000；比较四种 C 和两种 class_weight。C 越小，L2 正则越强。

导出保存 7×28+7=203 个系数/偏置数值，并核对 sklearn 与 PyTorch 概率数值等价。该模块不调用 StackingClassifier 自动重训 CNN，而是显式构建元特征和训练 LR。

### 6.3 MLP 与其它方法的关系

MLP 可学习多个模型、多个类别概率之间的非线性组合关系。它不是注意力模块、显式门控网络或参数平均，也没有直接访问 CNN 的中间视觉特征。

使用验证数据比较简单平均、线性模型与小型非线性模型，能够检验复杂度是否换来实际收益；但本次没有对 MLP 隐藏维度、学习率、Dropout 等做系统网格搜索，不能称其为全局最优结构。

### 6.4 历史自动选型与当前固定方案

主实验 20261027_123757_446601_FER2013 运行时，策略为：验证 Macro-F1 优先，并列时 Accuracy。该实验中自然胜出的是平衡 MLP。

随后按用户要求，当前代码将平衡 MLP 固定为最终技术路线；其它十二个配置保留为对照。新的 validation_report 同时记录：

- selected：指定的最终平衡 MLP。
- comparison_best：所有候选中验证指标最好的对照。

两者未来可能不同。best_fusion.pth 现在指正式最终模型，不保证它在每次新实验中都击败全部对照。历史报告未被改写成新的固定选型语义。

这种 holdout stacking 的前提是元训练样本没有参与基模型拟合。若未来将 CNN 在 FER2013 上微调，必须改用独立元训练子集或 OOF 预测，避免用基模型对自己训练图的拟合输出训练元模型。[Stacking 的预拟合风险说明](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)

## 7. 最终平衡 MLP 的训练方法

### 7.1 网络结构与参数量

~~~python
nn.Sequential(
    nn.Linear(28, 32),
    nn.GELU(),
    nn.Dropout(0.3),
    nn.Linear(32, 7),
)
~~~

参数量：

~~~text
第一层：28×32 + 32 = 928
第二层：32×7 + 7   = 231
总计：1,159 个可训练参数
~~~

这个“轻量”只指融合头。四个 CNN 的计算和权重仍然存在，完整系统不是只有 1,159 个参数。

### 7.2 类别平衡损失

设训练样本总数为 N，类别 c 的训练数量为 n_c，定义：

~~~text
w_c = N / (7 × n_c)

L_batch = (1/B) × Σ_i [ w_(y_i) × CrossEntropy(logits_i, y_i) ]
~~~

代码先用 reduction='none' 得到逐样本交叉熵，乘对应权重，再对批次取算术均值。这里不是按批次权重和再次归一化的另一种加权均值定义。

自然 MLP 将所有权重设为一。平衡 MLP 每张 Disgust 样本的损失权重约为每张 Happy 的 20.09 倍，目标是避免多数类主导训练。它不复制图片，不改变测试集比例，也不保证每个少数类别的 precision 和 recall 都同时提高。

### 7.3 实际超参数

| 配置项 | 数值/实现 |
|---|---|
| 输入/输出 | 28 维概率 → 7 维 logits |
| 隐藏层 | 32，GELU |
| Dropout | 0.3，仅训练启用 |
| 优化器 | AdamW |
| 学习率 | 0.001 |
| Weight decay | 0.001 |
| 元特征 batch size | 256 |
| 最大训练轮次 | 100 |
| 最佳模型标准 | 验证集 Macro-F1 |
| 最小改进量 | 1e-5，指标按 0～1 表示 |
| 早停 patience | 12 轮 |
| 样本顺序 | 每轮按固定种子生成的随机排列 |
| 随机种子 | 42 |
| 训练设备 | CUDA；验证前向也在所选设备，指标计算在 CPU |
| 精度 | FP32，无 AMP |
| 学习率调度 | 融合 MLP 未使用额外 scheduler |
| 融合阶段未使用 | Mixup/CutMix、EMA、标签平滑、平衡采样器 |

CNN 图像推理批次为 8，与 MLP 的元特征批次 256 是两个不同参数，不要混淆。

### 7.4 最佳轮次不是最后一轮

主实验平衡 MLP：

- 第 1 轮验证 Accuracy=51.77%、Macro-F1=43.91%。
- 第 44 轮取得保存的最佳 Macro-F1=51.43%，对应 Accuracy=58.41%。
- 第 56 轮结束，随后停止；部署使用的是最佳权重，不是第 56 轮最后权重。

自然 MLP 运行到第 100 轮，其保存的最佳轮次为第 97 轮，验证 Accuracy=61.66%、Macro-F1=50.96%。

训练损失是训练态、含 Dropout 的逐批目标；平衡与自然版本的损失权重不同，不能只比较两条 loss 的绝对大小来判断谁更好。

![融合训练的验证曲线](E:/Grade4/Final_design/codes/model_fusion/docs/fusion_validation_curves.png)

图中仅包含验证指标，点标记按 Macro-F1 保存的轮次。纵轴是局部范围，便于观察收敛；平衡与自然 MLP 的最佳 Macro-F1 差距仍只有约 0.47 个百分点。

## 8. 已使用的技巧、优化及证据边界

### 8.1 融合阶段实际实现的策略

| 技术 | 所解决的问题 | 当前实现/边界 |
|---|---|---|
| 冻结 CNN 与 inference_mode | 避免重复更新大网络、降低训练显存 | 不进行端到端反向传播 |
| eval 模式 | 保持基模型的 BN/Dropout 行为 | 不在目标数据上更新 BN 统计 |
| 离线 logits/概率缓存 | 多候选、多轮训练重复推理成本 | 匹配签名才复用 |
| 小型 MLP | 控制元模型复杂度 | 1,159 参数，没有大规模结构搜索 |
| 类别平衡交叉熵 | 少数类被多数类淹没 | 不额外叠加平衡采样 |
| AdamW、weight decay | 优化与正则化 | 未单独证明优于其它优化器 |
| Dropout=0.3 | 减轻元模型过拟合风险 | 未做去掉 Dropout 的因果消融 |
| 验证 Macro-F1 早停 | 关注类别覆盖，避免仅追总体正确率 | 不用测试分数早停 |
| 固定种子 | 提高实验可重复性 | 不保证不同 GPU/库版本逐位一致 |
| 原子写入与签名检查 | 避免半文件、过期模型和顺序混用 | 仍非完整数据血缘证明 |
| 时间戳实验、快照、日志 | 多次训练不覆盖，便于追踪 | 保留历史而非覆盖成新结论 |

### 8.2 计算与工程优化

- 6GB RTX 3060 Laptop 上一次只加载一个基模型提取特征。
- 当前默认 CNN batch=8；此前 batch=32 出现原生进程退出，但未定位原因，不能直接写成已证实的 OOM。
- CUDA DataLoader 使用 pin_memory，张量复制请求 non_blocking；实际吞吐仍受磁盘和解码影响。
- Windows 默认 DataLoader workers=0，避免不必要的多进程启动问题；哈希另用四线程池。
- 设置 torch_threads=4，避免小型元学习任务过度占用 CPU 线程。
- 文件/像素哈希保存在 SQLite，未变化文件可复用，旧哈希库通过只读连接导入。
- 每次实验保留本次使用的预测副本，另有按签名区分的共享缓存。
- LR 导出的 .pth 使用真实张量系数，并执行数值等价检查，不是把 pickle 改后缀。
- 测试报告的评估签名可识别同一个冻结模型与同一测试特征，避免无意义重复评估。

### 8.3 基模型预训练阶段的技巧：不是本次融合新增的

从原日志可以确认，部分 CNN 训练使用过 Mixup/CutMix、EMA、标签平滑、warmup、学习率调度、图像增强及类别加权。AffectNet66 还使用过加权采样；Fine-tune 和 DANN 使用过本地目标数据监督。

这些技巧的收益已被封装在读入的 .pth 中。本次 MLP 没有重新执行它们，也没有重新验证每个技巧的独立收益。不同基模型的具体设置应以各自原训练日志为准，不应把“某个模型用过 EMA”写成“四个模型及融合头全部使用 EMA”。

需要留意的历史策略是：AffectNet66 原代码同时使用逆频率加权采样和逆频率损失权重，存在少数类被重复补偿的可能。当前融合头只用一层损失加权；双重补偿是否造成源模型的跨域偏置，需要后续单独消融，本文不据此认定全部跌幅的原因。

## 9. 指标与验证比较

### 9.1 指标的含义

- **Accuracy**：总预测正确数 / 总样本数，多数类对它的影响更大。
- **Macro-Recall**：七个类别 recall 的等权平均，也即此任务的 balanced accuracy。
- **Macro-F1**：分别计算每类 precision、recall 和 F1，再等权平均，不等于先平均 precision/recall 后再计算 F1。
- **NLL**：真实类别概率的负对数损失，越低越好，评估的是概率输出与标签的整体一致性。

平衡 MLP 的 Accuracy 仍是普通 Accuracy，并没有把评估公式改成类别平衡指标。balanced=True 改变的是训练目标。

### 9.2 十三个候选在验证集上的结果

单位为百分比；下表全部是 3,508 张验证图片的结果，不是测试分数。

| 候选 | Accuracy | Macro-F1 | Macro-Recall |
|---|---:|---:|---:|
| soft_vote | 51.91 | 45.45 | 51.22 |
| weighted_avg/balanced=False | 52.02 | 45.08 | 50.67 |
| stack_lr/C=0.01/balanced=False | 59.38 | 48.35 | 50.24 |
| stack_lr/C=0.1/balanced=False | 59.52 | 48.59 | 50.28 |
| stack_lr/C=1.0/balanced=False | 59.66 | 48.79 | 50.38 |
| stack_lr/C=10.0/balanced=False | 59.46 | 48.62 | 50.22 |
| stack_mlp/balanced=False | 61.66 | 50.96 | 51.92 |
| weighted_avg/balanced=True | 52.08 | 45.56 | 51.52 |
| stack_lr/C=0.01/balanced=True | 56.50 | 49.74 | 56.18 |
| stack_lr/C=0.1/balanced=True | 56.76 | 50.01 | 56.79 |
| stack_lr/C=1.0/balanced=True | 56.76 | 50.17 | 57.04 |
| stack_lr/C=10.0/balanced=True | 56.81 | 50.19 | 57.05 |
| stack_mlp/balanced=True | 58.41 | 51.43 | 57.97 |

自然 MLP 的 Accuracy 比平衡 MLP 高约 3.25 个百分点，但 Macro-F1 低约 0.47 个百分点。按当时的验证选型目标，平衡 MLP 胜出是合理的目标函数选择，不是“准确率最高”的同义词。

这个 Macro-F1 差距较小，且 Disgust 验证样本只有 53 张。单个随机种子的结果不足以证明平衡 MLP 在统计上稳定优于自然 MLP。当前没有为了证实某个观点，把所有候选再放到测试集上重新选型；因此不能宣称自然 MLP 的测试准确率一定更高。

## 10. 测试结果与训练结果分析

主证据：[test_report.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/test_report.json>)。

### 10.1 同一测试划分上的总体表现

单位为百分比，NLL 除外。

| 模型 | Accuracy | Macro-F1 | Macro-Recall | NLL |
|---|---:|---:|---:|---:|
| affectnet66 | 32.81 | 30.44 | 36.53 | 2.3590 |
| finetune96 | 51.36 | 44.80 | 48.74 | 1.8022 |
| dann | 53.11 | 46.62 | 51.49 | 1.6452 |
| raf85 | 40.99 | 37.06 | 39.67 | 1.7407 |
| 平衡 MLP 融合 | 59.04 | 52.11 | 57.55 | 1.1061 |

![单模型与融合模型测试比较](E:/Grade4/Final_design/codes/model_fusion/docs/fusion_test_comparison.png)

相对最强单模型 DANN：

- Accuracy：53.11% → 59.04%，提高 5.93 个百分点。
- Macro-F1：46.62% → 52.11%，提高 5.49 个百分点。
- Macro-Recall：51.49% → 57.55%，提高 6.05 个百分点。
- 预测正确数：1,889 → 2,100，净增加 211 张。

以上是同一过滤后测试集内的对照，不是与历史源域 66%/85%/96% 直接比较。NLL 降低也不能等同于已执行概率校准。

### 10.2 最终模型各类别表现

| 类别 | 测试数量 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Neutral | 625 | 57.95 | 60.64 | 59.27 |
| Happy | 876 | 89.17 | 81.74 | 85.29 |
| Sad | 589 | 46.10 | 53.14 | 49.37 |
| Surprise | 407 | 60.22 | 80.34 | 68.84 |
| Fear | 521 | 44.35 | 21.11 | 28.61 |
| Disgust | 55 | 14.35 | 60.00 | 23.16 |
| Anger | 484 | 55.50 | 45.87 | 50.23 |

主要观察：

1. Happy 和 Surprise 相对较好，F1 分别为 85.29% 和 68.84%。
2. Fear 的召回只有 21.11%；521 张中正确 110 张，另有 149 张判为 Sad、90 张判为 Surprise。
3. Disgust 虽召回 60%，但 precision 只有 14.35%。55 张真实 Disgust 中正确 33 张，而模型总共预测 Disgust 230 张，存在 197 个假阳性。
4. 类别平衡确实强调少数类，但不能自动解决类间不可分性和误报问题。

![最终平衡MLP的混淆矩阵](E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/test_confusion.png)

### 10.3 是否明显过拟合

重新用已保存最终融合头在缓存特征上评估，得到：

| 划分 | Accuracy |
|---|---:|
| train | 58.89% |
| val | 58.41% |
| test | 59.04% |

没有出现“训练集接近满分、验证测试骤降”的典型大间隙。因此，继续增加 MLP 轮数并不是当前最优先的方向。更应关注元特征可分性、类别偏置、标注与目标域差异。

这只是观察，不证明模型已经达到最优，也不排除欠拟合、数据噪声或样本选择影响。当前没有按训练样本量绘制的学习曲线、多个种子与置信区间实验。

### 10.4 模型是否真正互补

从同一测试缓存计算（补充诊断数值保存在 [fusion_document_diagnostics.json](<E:/Grade4/Final_design/codes/model_fusion/docs/fusion_document_diagnostics.json>)，未重新训练或选型）：

- Fine-tune 与 DANN 的 top-1 一致率约 74.11%。
- 两者正确/错误指示量的 Pearson 相关系数约 0.693，表明错误相关性较强。
- 73.63% 的图片至少有一个基模型 top-1 正确；其余 938 张、约 26.37%，四个 top-1 都错误。
- 在这 938 张中，MLP 仍预测对了 78 张。

最后一点说明融合不等于在四个 top-1 中挑一个答案：它还能利用其它类别概率。所谓“至少一个专家正确”的真值 oracle 只能作为事后诊断，**不是一般 stacking 的理论准确率上限，也不是可部署成绩**。

### 10.5 为什么跨数据集仍然下降

源域 train/val/test 良好，只说明模型适应了该数据域；不能推出它对另一种采集与标注体系同样有效。FER 跨数据集研究也明确讨论了采集、条件分布和类别比例偏差。[跨数据集偏差研究](https://arxiv.org/abs/1904.11150)

本项目的可能机制包括：

- 图像域：裁剪范围、对齐、姿态、背景、光照、颜色、分辨率和人脸尺寸不同。
- 类别先验：例如目标数据中的 Disgust 极少，而部分源模型偏向预测该类。
- 标注条件：Fear/Surprise、Anger/Disgust、Sad/Neutral 的边界具有歧义。
- 训练目标：源域加权/采样策略会影响分类边界和置信分布。
- 信息瓶颈：融合只接收四组七维分类输出，不能重新读取被 CNN 分类投影丢弃的视觉细节。

AffectNet66 在本次测试中把 1,549 张判为 Fear、785 张判为 Disgust，合计约 65.62%；这是一种具体的目标域预测偏向，而非均匀随机错误。该观察不能单独区分域偏移、原训练加权和其它因素的因果贡献。

前期还做过每类 16 张、共 112 张 AffectNet 源域验证图的同图对照：原图约 66.07%，在内存中降到 48×48、转灰度并放大后仍约 66.07%。该小样本结果不证明低分辨率无影响，但不支持把全部跌幅仅归因于“输入从 48 放大到 224”。合成降采样也不能完整模拟 FER2013 的天然低清、压缩及裁剪差异。

### 10.6 历史 MMAFEDB 结果如何看

旧 MMAFEDB 实验保留在原目录，测试 14,879 张，平衡 MLP 的 Accuracy=50.41%、Macro-F1=43.66%、Macro-Recall=47.35%。

它与 FER2013 不是同一测试任务。不能把两者分数之差直接写成更换某种优化带来的增益；本地 MMAFEDB 抽样同样大量为 48×48，换名不等于换到高分辨率域。

## 11. 工程实现、缓存和实验可复现性

### 11.1 技术栈

| 技术 | 用途 | 主实验记录版本 |
|---|---|---|
| Python / PowerShell | 核心实现与 Windows 入口 | Python 3.10.14 |
| PyTorch / torchvision | CNN与MLP、GPU、导出 | 2.3.0+cu121 / 0.18.0+cu121 |
| timm | 构建原骨干 | 1.0.24 |
| NumPy | 元特征、数值与缓存 | 1.26.4 |
| Pillow / OpenCV | 解码、RGB、resize | 9.3.0 / 4.10.0.84 |
| scikit-learn | LR、权重、分类指标 | 1.7.2 |
| SciPy | SLSQP权重优化 | 1.11.4 |
| SQLite / hashlib | 哈希复用与签名 | Python标准库 |
| concurrent.futures / tqdm | 哈希线程池与进度 | 标准库 / 4.70.0 |
| Matplotlib | 混淆矩阵与本文曲线 | 3.10.1 |
| ONNX / ONNX Runtime | 图格式、检查、CPU/GPU推理 | 1.17.0 / 1.22.0 |
| Gradio、RetinaFace | 既有demo界面与上游检测/对齐 | 不属于融合头训练 |

表中是主实验 environment.json/导出报告实际记录，不是 requirements 最低版本承诺。硬件为 RTX 3060 Laptop，显存约 6GB。

### 11.2 缓存签名与完整性检查

签名覆盖模型元数据/权重 SHA-256、有序样本清单与 PREPROCESS_VERSION。图片路径、标签、来源键、哈希、大小及修改时间等随清单参与校验。

提取前检查原文件大小和修改时间；读取缓存时检查签名、[N,7] 形状和有限值；组合特征再校验 [N,28]、非负值、每块概率和及七类覆盖。模型顺序改变、权重改变或清单改变时，不能继续混用旧缓存。

未变化文件的哈希优先从 SQLite 复用，但这不是抵抗人为保留大小/时间戳修改的安全承诺。未知身份和跨裁剪重复也不因此被完全解决。

### 11.3 时间戳、配置和日志

每次正式完整训练创建北京时间 UTC+8 的微秒时间戳目录，发生碰撞时再加唯一后缀。保存：

- 原始与有效配置、训练配置、依赖版本和 GPU 信息。
- 模型路径/哈希、数据审计、排除清单及三份 manifest。
- 每次调用日志、运行状态、逐轮历史和全部候选。
- 最终 .pth、验证/测试报告、混淆矩阵及版本化 ONNX 导出。

同一模型与数据可复用共享预测，但在本次实验中保留副本。对已训练实验再次 train 会新建实验、复用输入后拟合，不覆盖旧权重和报告。

JSON、缓存复制等使用临时文件加替换；异常和 KeyboardInterrupt 写入状态。原生进程来不及写结束状态时，下次续接会检查旧 PID 并标记 aborted。没有将所有失败类型都伪装成训练完成。

种子固定为 42，但当前未强制启用所有 PyTorch 确定性算法，不保证不同设备/库版本逐位一致。多种子稳定性仍是待补实验。

## 12. ONNX 导出与 demo 推理接口

相关实现：[cnn4_export.py](<E:/Grade4/Final_design/codes/model_fusion/cnn4_export.py>)。参考导出方式来自 [Backbone_train/export_onnx.py](<E:/Grade4/Final_design/codes/emotion_recognition/Backbone_train/export_onnx.py>)。

### 12.1 导出的不是孤立 MLP

只导出一个 [N,28]→[N,7] 的头，无法直接适配 demo 的图像输入。当前导出将四个 CNN 和同一份 MLP 权重放入同一个图：

~~~text
已归一化的人脸 [N,3,224,224]
 → 四个冻结CNN
 → 每个CNN各自softmax
 → [N,28]拼接
 → 平衡MLP
 → 原始logits [N,7]
~~~

使用 torch.onnx.export，opset=17、FP32、eval、常量折叠，仅 batch 轴动态；固定通道与空间尺寸。没有进行 FP16/INT8 量化、知识蒸馏或未经验证的图简化。权重内嵌，不使用 external_data 旁挂文件。

### 12.2 与普通 CNN ONNX 相同的外部契约

| 项目 | 契约 |
|---|---|
| 输入名称 | input |
| 输入类型/形状 | float32，[N,3,224,224] |
| 输入颜色与归一化 | RGB、ImageNet，图外执行 |
| 输出名称 | output |
| 输出类型/形状 | float32，[N,7] |
| 输出含义 | 原始融合 logits，不是最终概率 |
| 类别顺序 | Neutral,Happy,Sad,Surprise,Fear,Disgust,Anger |
| demo类型 | CNN，不是YOLO或新的Fusion类型 |

[demo CNN 后端](<E:/Grade4/Final_design/codes/demo/combined/backend/expression_recognition.py>) 已执行 BGR→RGB、resize、归一化与最终 softmax。内部四次 softmax 是构造元特征，不能因此再给最后 MLP 输出加 softmax，否则 demo 会进行第二次最终 softmax，改变置信度。

使用 ONNX 时不再需要原始 .pth 或外部 Facial-reco 目录；使用 CNN4Predictor 的 .pth 方式时，则仍需要四份源权重。

### 12.3 导出验证与发布

1. 核验融合头确为 balanced MLP，以及四个权重的哈希。
2. 生成 best_model.pending.onnx，运行 onnx.checker 与权重内嵌检查。
3. 验证输入输出类型、名称、维度和动态 batch。
4. 对比 CPU 随机 batch=1/2、真实验证人脸 batch=1/2/7 的 PyTorch 与 ORT logits、概率和 top-1。
5. 对比顺序计算的原融合头，检查拼接顺序。
6. 实际调用 demo 后端 predict_expression，核对 BGR 输入、概率和标签。
7. 按请求尝试 CUDA；区分实际激活、CPU回退和数值失败。
8. 验证成功后才发布 best_model.onnx、model_contract.json、export_report.json 和 latest_export.json。

主导出的 CPU 最大 logits 误差约 4.77×10⁻⁶，最大概率误差约 7.75×10⁻⁷，真实 demo 后端检查通过。这是数值兼容验证，不是重新跑过整套 ONNX 测试准确率的声明。

ONNX 文件为 289,580,302 字节，约 289.58MB / 276.17MiB。单文件包装不等于计算量变成一个 CNN；四个骨干的运行成本仍然存在。

正式产物：[best_model.onnx](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/exports/20261027_150249_340431_balanced_mlp/best_model.onnx>)。源模型与导出哈希：

~~~text
best_fusion.pth SHA-256
3df6f235ed2d6943caa9e62a7a1671c0e3a1b3e3cf6524fd2c431cd7115b7ae5

best_model.onnx SHA-256
95946a638f8c08e816742d7c9994a97c992e8db2feec17b34947dd0f61a97e16
~~~

## 13. GPU 验证状态与使用边界

### 13.1 不应只检查“CUDA可用列表”

PyTorch 能使用 CUDA，不代表 ORT 的 CUDA/cuDNN DLL 已正确加载。get_available_providers() 列出 CUDAExecutionProvider，也不证明会话和算子实际执行在 GPU。[ORT 官方说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

2026-10-27 初次导出报告记录的是 CUDA 不可用、CPU验证通过。2026-10-28 完整激活 yolo 后，已实际通过同一 ONNX 的 GPU 推理。历史 export_report 未回写，这两个日期的结果不矛盾。

关键差别是完整 conda 激活会把环境的 Library/bin 等目录带入 DLL 搜索路径；仅直接指定 yolo/python.exe 不等价于完整激活。复测时环境已有 cuDNN 9.14；没有在检查中安装依赖或修改系统环境。

### 13.2 已完成的补充诊断

来自 2026-10-28 会话中的临时诊断记录：

- 实际会话包含 CUDAExecutionProvider，且已完成推理，而非只建立会话。
- 执行记录显示卷积算子事件在 CUDA 上执行；部分形状等轻型操作仍在 CPU，是正常的混合分配。
- batch=1/2 严格 FP32 对照最大 logits 误差约 2.86×10⁻⁶，分类一致。
- 关闭 TF32、采用 HEURISTIC 卷积搜索的诊断中，预热后单图 GPU 约 148ms，CPU 约 377ms。
- demo 默认 GPU 设置另测约 79ms/张，设置与严格 FP32 诊断不同，不能混为同一组测速。

以上不是正式端到端视频 benchmark；不包含人脸检测、对齐、视频解码或 Gradio 界面开销，也不保证所有机器、批次与功耗设置获得相同速度。临时 profiling 文件已清理，原始导出报告仍保留其初次验证状态。

### 13.3 前端集成状态

本项目已验证“与现有 CNN 分支接口兼容”，但本次代码状态尚未把 Fusion 加入 frontend_demo.py 的下拉菜单。未来接入时使用 model_type=CNN、cnn_image_size=224、固定七类标签与该 ONNX 路径即可；无需前端自行拼接二十八维输入，也不需要同时加载四份外部 ONNX。

## 14. 运行、产物与复核入口

### 14.1 正式训练与导出

~~~powershell
Set-Location -LiteralPath "E:\Grade4\Final_design\codes"
conda activate yolo

# 审计、CNN特征、候选对照、平衡MLP、测试、ONNX导出
& "E:\Grade4\Final_design\codes\model_fusion\run_cnn4.ps1" -Device cuda

# 仅导出已有主实验，不重新训练
& "E:\Grade4\Final_design\codes\model_fusion\run_cnn4.ps1" -Stage export -RunDir "E:\Grade4\Final_design\codes\model_fusion\runs\cnn4\20261027_123757_446601_FER2013" -Device cuda
~~~

分阶段入口为 check、prepare、extract、train、evaluate、export、predict；all 是默认全流程。Smoke 仅工程检查，SkipExport 可跳过自动导出。

### 14.2 主实验产物索引

| 证据/实现 | 入口 |
|---|---|
| 配置 | [cnn4_config.json](<E:/Grade4/Final_design/codes/model_fusion/cnn4_config.json>) |
| 基模型真实路径与哈希 | [models.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/models.json>) |
| 训练时有效配置 | [training_config.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/training_config.json>) |
| 数据审计 | [data_audit.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/data_audit.json>) |
| 排除样本清单 | [excluded.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/excluded.json>) |
| 十三个验证对照 | [validation_report.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/validation_report.json>) |
| 自然MLP训练历史 | [history](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/histories/stack_mlp_balanced_False.json>) |
| 平衡MLP训练历史 | [history](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/histories/stack_mlp_balanced_True.json>) |
| 最终测试报告 | [test_report.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/test_report.json>) |
| 初次ONNX验证报告 | [export_report.json](<E:/Grade4/Final_design/codes/model_fusion/runs/cnn4/20261027_123757_446601_FER2013/exports/20261027_150249_340431_balanced_mlp/export_report.json>) |
| 单元测试 | [test_cnn4.py](<E:/Grade4/Final_design/codes/model_fusion/test_cnn4.py>) |
| 本文图表再生成 | [build_fusion_document_assets.py](<E:/Grade4/Final_design/codes/model_fusion/docs/build_fusion_document_assets.py>) |
| 缓存特征补充诊断 | [fusion_document_diagnostics.json](<E:/Grade4/Final_design/codes/model_fusion/docs/fusion_document_diagnostics.json>) |

已完成的十九项回归测试覆盖数据排除、标签冲突、跨划分重复、LR导出数值、缓存顺序、跨实验复用、运行隔离/日志、最终固定MLP策略，以及小型替身CNN的动态batch ONNX接口。单元测试不替代真实四模型导出验证；真实验证由 export 阶段另外完成。

全部训练输出只写当前项目子目录；外部数据与 Facial-reco 权重只读。旧六模型活动代码已经移除，清理前源码在 runs/maintenance/20261027_145512_148208/source_before_cleanup.zip，历史模型、缓存、日志与报告没有删除。

## 15. 尚未实现的改进与推荐优先级

以下均为待验证建议，不属于当前成绩已经使用的技术。

1. **先补数据溯源与评估协议**：记录 Domestic 原发布者、许可、转换脚本及身份/原图分组；核验本地 FER/RAF 与官方划分对应关系。
2. **做低成本输出消融**：单/双/三/四模型，删除某一专家，概率与中心化logits输入，以及仅在训练/验证拟合的概率校准。不能由弱单模型分数直接推断其融合价值为零。
3. **改进基模型目标域适应**：在FER训练域微调一个强CNN作对照，加入与目标一致的低分辨率、灰度、模糊增强；后续stacking必须重新安排独立元训练子集或OOF。
4. **比较中间特征融合**：冻结CNN的池化特征比七维分类输出保留更多信息，但维度、缓存规模与过拟合风险也更高；PCA等处理必须只在训练集拟合。
5. **处理标注不确定性**：可研究FER+的多标注者投票和软标签；它与FER2013是同一批图像，不能当作额外独立测试数据，也不能解决低分辨率问题。[FER+ 官方项目](https://github.com/microsoft/FERPlus)
6. **验证统计稳定性和部署成本**：多随机种子、按原图/身份分组的置信区间、留一数据集测试、不同人脸尺寸/姿态分组、端到端延迟；如需提速，再研究蒸馏或量化并重新验证精度。

当前没有“已经做完”的端到端微调、特征级融合、知识蒸馏、量化、温度校准、测试时自适应、人口属性公平性评估或跨摄像头通用性证明。

## 16. 技术视频英文演讲稿（约90秒）

建议以每分钟约135～140词朗读，技术名词与结果数字处留短暂停顿。正文约206词，约88～92秒；个人语速不同，正式录制前应计时排练。

This module combines pretrained CNNs for seven-class facial expression recognition.

We use four models: an AffectNet-trained ConvNeXt, a fine-tuned EfficientNet, a domain-adapted EfficientNet, and a RAF-DB-trained MobileNet. The two EfficientNets also learn from our local Emotion-Domestic dataset.

All four networks stay frozen. We audit duplicates and training-data overlap, then run each network once to cache its seven logits. After softmax, we concatenate the results into a twenty-eight-dimensional feature vector.

Caching keeps GPU memory manageable and avoids repeating expensive CNN inference when we train different fusion heads.

Using FER2013, we compare thirteen configurations, including voting, weighted averaging, logistic regression, and multilayer perceptrons.

Our final fusion head is a class-balanced MLP with thirty-two hidden units. We train it using weighted cross-entropy and AdamW, with dropout and weight decay for regularization. Validation macro-F1 determines early stopping and the best checkpoint; test labels never select the model.

On our filtered test set, fusion achieves fifty-nine percent accuracy and fifty-two point one percent macro-F1, improving accuracy by five point nine percentage points over the strongest individual CNN.

Finally, we export all four CNNs and the fusion head as one GPU-capable ONNX model, matching the demo’s existing image-to-logits interface.

Fusion helps, but low resolution, ambiguous labels, and domain shift remain important limitations.

### 16.1 建议配画面

| 参考时间 | 画面与要点 |
|---|---|
| 0–15秒 | 四个CNN卡片，标出AffectNet、Domestic、RAF来源 |
| 15–35秒 | 冻结图标、审计、四组七维输出拼成二十八维缓存 |
| 35–60秒 | 十三个对照，平衡MLP结构与训练/验证分离 |
| 60–75秒 | 测试柱状图，强调59.0%、52.1%及+5.9个百分点 |
| 75–90秒 | 单ONNX接口、GPU，最后显示domain shift与低清限制 |

时间段只是剪辑分配，不是额外朗读内容。可直接使用本文两张PNG作为训练与结果画面；不要把当前“接口兼容”配成已经集成完成的前端菜单截图。

## 附录A：基模型权重指纹

以下为主实验 models.json 记录的完整 SHA-256：

~~~text
affectnet66
aef72af739fb360d3a9b9f7d6c3d6dc06fcad5caf571a8e52af791f9c58b39b5

finetune96
48d53939ea25a1b37938c95d48fa557290f087b1696eba451aba7acc10df9605

dann
3561c612e2aa828f73d8f8094efb0570b05d14a3d6d456f483742c8c532a3e1a

raf85
12914511d9a7cf675426e243341c3c87eec8363f68adb842708158afd242d7c1
~~~

## 附录B：结论的安全表述

可以说：

> 在本地审计过滤后的FER2013协议上，冻结四CNN的类别平衡MLP融合，相对最强单模型提高了准确率和Macro-F1；完整模型可以在正确激活的yolo环境中通过ONNX Runtime使用GPU，并兼容现有CNN推理接口。

不应说：

- “模型在所有新数据集上都能达到59%或优于单模型。”
- “96%的源域模型在FER2013也应达到96%。”
- “平衡MLP的准确率最高。”
- “数据审计已经证明完全没有身份泄漏或标签问题。”
- “只训练了一千多个参数，所以部署只需要一个轻量CNN。”
- “GPU会话列表里出现CUDA，就证明所有算子使用GPU。”
- “本次成绩使用了特征融合、蒸馏或端到端微调。”
- “ONNX已经集成前端”，或“当前历史导出报告已改写为GPU通过”。

本文的目标是准确说明已实现的工程方案及其证据，而不是把单次验证中的胜出解释成普适最优方法。
