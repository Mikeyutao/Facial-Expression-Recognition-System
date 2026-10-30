# Four-CNN Fusion: Frozen Experts, a Class-Balanced MLP and ONNX Deployment

Code: [model_fusion](README.md)

Reported experiment: `20261027_123757_446601_FER2013`

## Abstract

Four pretrained CNNs with different architectures and training sources act as frozen experts. Each produces seven logits; separate softmax operations and fixed-order concatenation produce 28 probability features. A class-balanced MLP learns a seven-class expression classifier from these features without updating any CNN parameters.

The method is output/decision-level late fusion, specifically holdout stacking or blending with pretrained frozen experts. It does not average network parameters or use intermediate visual features, out-of-fold CNN retraining or knowledge distillation.

On the audited, filtered FER2013 test split, the final model achieves **Accuracy 59.04%, Macro F1 52.11% and Macro Recall 57.55%**. Accuracy improves by 5.93 percentage points over DANN, the strongest individual CNN on the same split. All four CNNs and the MLP are packaged into one self-contained ONNX model with the demo's image-input, raw-logit-output interface.

Implementation and experiment reports support the main results. Cached-feature diagnostics and GPU checks provide supplementary evidence. Explanations of domain shift are interpretations rather than causal ablations or claims of universal superiority.

## 1. Task and fusion rationale

### 1.1 Task and labels

The input is an already cropped face image. The output is one of seven expressions and its probability distribution. Class IDs are fixed:

```text
0 Neutral
1 Happy
2 Sad
3 Surprise
4 Fear
5 Disgust
6 Anger
```

Folder names are normalized through the alias table in [config.py](config.py), rather than assigned IDs alphabetically. Predictions classify visible facial appearance and do not reliably measure an individual's internal emotional state.

### 1.2 Complementarity between experts

Different training datasets, backbones and objectives may produce complementary errors. The system includes ConvNeXt-Tiny, EfficientNetV2-S and MobileNetV3-Large, with independent training, fine-tuning and domain-adversarial training. ConvNeXt is a CNN.

These are not four independent data sources: the fine-tuned and DANN EfficientNets both use AffectNet and local Domestic data. Their errors can remain strongly correlated. Architecture and training diversity motivate the selection, while target-domain validation determines whether useful complementarity exists.

### 1.3 Probability stacking

Retaining all seven probabilities preserves alternative class hypotheses that top-1 voting discards. The 28-dimensional input is small enough to cache and supports comparisons between averaging, linear and nonlinear heads.

Separate softmax operations normalize each expert's output range before combination. This does not establish probability calibration: confidence, temperature and class bias can still differ. The pipeline does not apply temperature/vector calibration or an additional `StandardScaler`.

## 2. Base models and dataset provenance

### 2.1 Checkpoints and loading

The four source checkpoints are supplied under configurable `weights_root`. Their paths, relative to that root, are listed in the [README](README.md#models-and-training) and [configuration](cnn4_config.json).

| ID | timm backbone | Recorded training source |
|---|---|---|
| `affectnet66` | `convnext_tiny` | AffectNet |
| `finetune96` | `tf_efficientnetv2_s` | AffectNet initialization, followed by Domestic fine-tuning |
| `dann` | `tf_efficientnetv2_s` | Supervised domain-adversarial training on AffectNet and Domestic |
| `raf85` | `mobilenetv3_large_100` | RAF-DB |

The [runtime](cnn4_runtime.py) creates matching seven-output timm networks without downloading pretrained weights. It strips distributed-training `module.` prefixes and checks parameter names/shapes using `strict=True`. For training checkpoints it loads stored model/EMA parameters without performing EMA updates. DANN loading takes only `backbone.*`, including the classifier, and excludes its domain discriminator. Export and `.pth` prediction verify checkpoint SHA-256 against bundle metadata.

Fusion reads these checkpoints without retraining the CNNs. Identifiers such as 66, 96 and 85 refer to source experiments, not FER2013 test accuracies or independently reproduced source-domain scores.

### 2.2 AffectNet and the local AffectNet_2026 subset

AffectNet contains internet-collected images and manual annotations for expression and affect research. See the [original AffectNet paper](https://arxiv.org/abs/1708.03985).

Base-model logs record 117,068 training images and 3,500 validation images for the local seven-class `AffectNet_2026` subset. That name describes local organization; it does not establish an official 2026 release or equivalence to the full public dataset.

### 2.3 Local Emotion-Domestic data

The fine-tuned and DANN models use local `emotion-domestic` data. Logs record 49,601 training images. Fine-tuning uses 5,000 images from `emotion-domestic/test` for validation; DANN logs use `emotion-domestic/val` for target-domain validation.

Available repository metadata does not establish the original publisher, download source, annotation procedure or licence. The data therefore cannot be assumed to represent a particular country, demographic group or acquisition condition. The folder named `test` participates in fine-tuning validation/model selection and cannot also establish independent test performance. Differences between the supplied folder layout and training-log split names leave the conversion/split mapping incomplete.

### 2.4 RAF-DB and local train_new

RAF-DB is an in-the-wild expression dataset with crowdsourced annotation; see its [original paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.html).

RAF85 logs record 14,871 images in `RAF-DB/train_new` and 3,068 in `RAF-DB/val`. These local preprocessing/reorganization records do not establish equivalence to official splits or reveal every expansion step behind `train_new`. All available RAF data is included as overlap-exclusion reference data rather than used as the fusion test set.

### 2.5 Fine-tuning and DANN objectives

Fine-tune96 initializes from a separate AffectNet EfficientNetV2-S checkpoint reported at 65.8%, then fine-tunes on Domestic. It does not initialize from the architecturally different ConvNeXt66.

The DANN training code combines gradient reversal and domain discrimination with both source and target classification losses:

```text
loss = source_classification_loss
     + target_classification_loss
     + lambda_domain * domain_classification_loss
```

Gradient reversal encourages discriminative features that conceal domain identity, while the domain discriminator is optimized normally. Because target expression labels are used, this implementation is **supervised domain-adversarial training**, rather than the unsupervised target-domain setting of the [original DANN method](https://www.jmlr.org/beta/papers/v17/15-239.html). Its adaptation concerns AffectNet and Domestic, not FER2013 or an arbitrary unseen domain.

### 2.6 Fusion dataset and audited splits

The fusion dataset is `FER2013/images_by_split` under configurable `dataset_root`. FER2013 originates from the 2013 expression-recognition challenge; see the [challenge report](https://arxiv.org/abs/1307.0414) and [data page](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data).

The local package uses train/val/test class folders and mostly 48x48 grayscale faces. Converting to RGB and enlarging to 224x224 satisfies the CNN input shape without recovering lost detail. The local files have not been matched row by row against the official pixel CSV, so results use the description **local filtered FER2013 protocol**.

| Split | Scanned | Retained | Excluded | Purpose |
|---|---:|---:|---:|---|
| train | 28,709 | 26,912 | 1,797 | Fit fusion heads |
| val | 3,589 | 3,508 | 81 | Compare candidates, choose checkpoints and stop training |
| test | 3,589 | 3,557 | 32 | Evaluate the frozen model |
| Total | 35,887 | 33,977 | 1,910 | Preserve split boundaries |

Reference auditing covers 242,709 local base-data images. Exclusions comprise 160 `label_conflict` and 1,750 `duplicate_or_shared_source` records. The report lists no additional `base_dataset_overlap` exclusions; the 1,910 removals cannot all be described as overlap with base-model training data.

### 2.7 Class distribution and loss weights

Weights below apply to training loss, not sampling or validation/test distributions.

| ID / class | train | val | test | Approximate training weight |
|---|---:|---:|---:|---:|
| 0 / Neutral | 4,822 | 599 | 625 | 0.797 |
| 1 / Happy | 7,030 | 888 | 876 | 0.547 |
| 2 / Sad | 4,677 | 646 | 589 | 0.822 |
| 3 / Surprise | 2,460 | 381 | 407 | 1.563 |
| 4 / Fear | 3,797 | 484 | 521 | 1.013 |
| 5 / Disgust | 350 | 53 | 55 | 10.984 |
| 6 / Anger | 3,776 | 457 | 484 | 1.018 |

Happy has about 20.09 times as many training examples as Disgust, motivating class-balanced loss.

## 3. Data audit and leakage controls

Implementation: [cnn4_data.py](cnn4_data.py). Each run saves `data_audit.json`, `excluded.json` and split manifests.

### 3.1 Duplicate identifiers

- **Source-filename keys** remove known MMAFEDB/ExpW row/expression prefixes to group face crops from the same photograph.
- **File SHA-256** identifies byte-identical images across paths.
- **Decoded-pixel SHA-256** hashes RGB dimensions and pixels to identify equivalent decoded content despite metadata or encoding differences.

Filename grouping is not identity recognition, and pixel hashing is not perceptual hashing. Different crops, rescaling, lossy recompression and unknown identities can escape detection.

### 3.2 Exclusion order and conflicts

Splits are processed with test, validation, training priority, retaining shared content/source in only one split. Conflicting class labels for shared content/source trigger conservative exclusion. A conflict can involve valid faces with different expressions from the same photograph, so source grouping can also remove legitimate examples.

Formal preparation stops for missing base-reference directories, unreadable reference images or insufficient retained class coverage. Original images remain read-only; exclusion removes manifest entries rather than files.

### 3.3 Test-label access

Test images/labels do not fit fusion parameters, stop training or select candidate methods. **The audit does read test class labels to detect cross-split label conflicts**, then applies predefined exclusion rules. The result is a filtered held-out evaluation, not a protocol where test labels are never accessed anywhere. It should not be directly equated with the original unfiltered official benchmark.

### 3.4 Smoke mode

Smoke defaults to eight images per class per split. Its base-reference exclusion uses source filenames without the full reference-content hashing audit. It checks pipeline operation, cannot support formal performance claims and is rejected for deployment export.

## 4. Preprocessing and frozen inference

Implementation: [cnn4_runtime.py](cnn4_runtime.py).

1. Decode and convert to RGB, expanding grayscale to three channels.
2. Resize to 224x224 with OpenCV `INTER_LINEAR`.
3. Convert to FP32 and divide by 255.
4. Normalize by ImageNet mean `(0.485,0.456,0.406)` and std `(0.229,0.224,0.225)`.
5. Convert HWC to CHW; batches have shape `[B,3,224,224]`.

```text
normalized_pixel[c] = (RGB_pixel[c] / 255 - mean[c]) / std[c]
```

This matches the saved CNN validation preprocessing. Extraction applies no random flipping, color perturbation or additional face detection to the prepared classification images.

`requires_grad_(False)` and `torch.inference_mode()` prevent CNN backpropagation. `eval()` disables Dropout and preserves BatchNorm running statistics. One CNN is loaded at a time and its GPU resources are released after extraction; all four need not reside in GPU memory during feature preparation.

## 5. Meta-features and inference

### 5.1 Definition

For four frozen experts `f_1 ... f_4`:

```text
z_k = f_k(image),  z_k in R^7
p_k,c = exp(z_k,c - max_j z_k,j) / sum_j exp(z_k,j - max_j z_k,j)
x = concatenate(p_1, p_2, p_3, p_4),  x in R^28
```

Subtracting the maximum logit stabilizes softmax. The fixed expert order is:

```text
affectnet66 -> finetune96 -> dann -> raf85
```

Blocks `x[0:7]`, `x[7:14]`, `x[14:21]` and `x[21:28]` are nonnegative and each sums to one. There are 28 input values, rather than 28 trainable parameters or 28 independent degrees of freedom.

### 5.2 Offline training cache

```text
Target-domain images
  -> four frozen CNNs, one at a time
  -> four sets of seven logits -> separate softmax
  -> cached [N,28] probabilities and [N] labels
  -> train fusion heads; CNNs stay fixed
```

Per-expert files such as `predictions/train.affectnet66.npz` contain `[N,7]` logits. Combined files such as `predictions/train.npz` contain `X`, `y`, sample paths, ordered model IDs and a signature.

The reported training matrix is `[26912,28]`, with validation `[3508,28]` and test `[3557,28]`. Uncompressed FP32 training features occupy about 2.87 MiB and fit in GPU memory. MLP epochs reuse these features without rerunning CNN image inference. Reuse requires matching data, model and preprocessing signatures.

### 5.3 Online inference

Every new image runs through all four CNNs, then probability concatenation and the MLP. Deployment does not read training images, true labels or cached training predictions. Offline caching reduces training cost rather than the CNN work needed for new images.

## 6. Thirteen fusion comparisons

Implementation: [run_cnn4.py](run_cnn4.py). Four individual CNN baselines are separate from the thirteen fusion configurations.

| Method | Configurations | Implementation |
|---|---:|---|
| Soft voting | 1 | Equal average of four probability vectors |
| Learned weighted average | 2 | Nonnegative global weights summing to one; unweighted/balanced NLL |
| Logistic regression stacking | 8 | `C=0.01, 0.1, 1, 10`, each unweighted/balanced |
| MLP stacking | 2 | Same network, unweighted/balanced loss |
| Total | 13 | Configurations, not thirteen network architectures |

### 6.1 Weighted averaging

The output is `sum_k w_k p_k`, where `w_k >= 0` and `sum_k w_k = 1`. SciPy SLSQP minimizes training NLL with `maxiter=500`, `ftol=1e-10`. Each expert's weight is shared across classes. Balancing changes training sample weights and does not introduce per-image expert routing.

### 6.2 Multiclass logistic regression

Scikit-learn `LogisticRegression` fits a seven-class linear softmax on 28 features using L-BFGS and `max_iter=3000`. Smaller `C` means stronger L2 regularization. The `.pth` representation stores `7*28+7=203` coefficient/bias values, with sklearn/PyTorch probability-equivalence checks. Features are built explicitly; `StackingClassifier` does not retrain the CNNs.

### 6.3 Nonlinear stacking and final-model policy

The MLP learns nonlinear relationships across experts and classes. It has no attention, explicit gating or intermediate CNN features. The comparison evaluates whether a small nonlinear head improves validation metrics, without claiming a globally optimal hidden size, learning rate or Dropout value.

The final route is fixed to `stack_mlp/balanced=True`. `validation_report.json` records `selected` and `comparison_best`; the latter may differ in a new run. `best_fusion.pth` denotes the configured final model, not a guarantee that it wins every comparison. In the reported experiment, balanced MLP also has the highest validation Macro F1.

Holdout stacking assumes meta-training samples were not used to fit the experts. Target-domain CNN fine-tuning would require an independent meta-training subset or out-of-fold predictions. See the [prefitted stacking documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html).

## 7. Balanced MLP training

### 7.1 Architecture and parameter count

```python
nn.Sequential(
    nn.Linear(28, 32),
    nn.GELU(),
    nn.Dropout(0.3),
    nn.Linear(32, 7),
)
```

```text
First layer:  28*32 + 32 = 928
Second layer: 32*7 + 7   = 231
Total:                    1,159 trainable parameters
```

Only the fusion head is this small; all four CNNs remain in the complete system.

### 7.2 Class-balanced loss

With `N` training samples and `n_c` examples of class `c`:

```text
w_c = N / (7 * n_c)
L_batch = (1/B) * sum_i [w_(y_i) * CrossEntropy(logits_i, y_i)]
```

The implementation multiplies unreduced per-sample cross-entropy by sample weights and takes an arithmetic batch mean. It does not divide by the batch sum of weights. The unweighted MLP uses weights of one. A Disgust example receives about 20.09 times a Happy example's weight. No images are duplicated, and no additional balanced sampler is used. Balancing does not guarantee simultaneous precision/recall improvement for every minority class.

### 7.3 Experiment settings

| Setting | Value |
|---|---|
| Input/output | 28 probabilities / 7 logits |
| Hidden layer | 32 units, GELU |
| Dropout | 0.3 during training |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.001 |
| Meta-feature batch size | 256 |
| Maximum epochs | 100 |
| Checkpoint criterion | Validation Macro F1 |
| Minimum improvement | `1e-5` on a 0-1 metric scale |
| Early-stopping patience | 12 epochs |
| Sample order | Seeded random permutation each epoch |
| Seed | 42 |
| Recorded training device | CUDA; metric calculation on CPU |
| Precision | FP32, without AMP |
| Scheduler | None for the fusion MLP |
| Other fusion-stage strategies | No Mixup/CutMix, EMA, label smoothing or balanced sampler |

CNN image batch size 8 is separate from MLP feature batch size 256.

### 7.4 Selected checkpoint and convergence

The balanced MLP starts at validation Accuracy 51.77% and Macro F1 43.91%. Epoch 44 has the saved best Macro F1 of 51.43%, with Accuracy 58.41%. Training ends at epoch 56; inference uses epoch 44's weights. The unweighted MLP runs for 100 epochs and selects epoch 97, with Accuracy 61.66% and Macro F1 50.96%.

Training losses include Dropout and use different weighting objectives, so their absolute magnitudes are not directly comparable as evidence of model quality.

![Fusion validation curves](docs/fusion_validation_curves.png)

Dots mark checkpoints selected by Macro F1. The local vertical ranges make convergence visible; the best Macro F1 difference is only about 0.47 percentage points.

## 8. Implemented training and engineering strategies

| Strategy | Purpose and evidence boundary |
|---|---|
| Frozen CNNs and inference mode | Reduce training memory/computation; no end-to-end backpropagation |
| Evaluation mode | Preserve source BN statistics and disable expert Dropout |
| Logit/probability caching | Avoid repeated CNN inference across candidates/epochs; signature-checked reuse |
| Small MLP | Limit head complexity to 1,159 parameters; no extensive architecture search |
| Weighted cross-entropy | Emphasize underrepresented classes without additional balanced sampling |
| AdamW and weight decay | Optimization/regularization; no isolated optimizer superiority claim |
| Dropout 0.3 | Regularization; no causal Dropout ablation |
| Validation Macro F1 and patience | Select checkpoints for class coverage without test-score early stopping |
| Seed 42 | Aid reproducibility without promising bitwise agreement across devices/libraries |
| Atomic writes and signatures | Reduce partial-file, stale-feature and ordering errors |
| Timestamped runs, snapshots and logs | Preserve experiment inputs, outputs and configuration context |

Extraction loads one expert at a time on the recorded 6 GB RTX 3060 Laptop GPU. CUDA DataLoaders use pinned memory and nonblocking transfers; throughput still depends on image decoding and storage. Defaults are image batch 8, DataLoader workers 0 on Windows, four hashing threads and four PyTorch threads. SQLite reuses hashes for unchanged files, and each experiment retains prediction copies alongside shared signature-keyed caches. Evaluation signatures identify repeated evaluation of the same frozen model/features.

Some source-CNN training logs record Mixup/CutMix, EMA, label smoothing, warmup, scheduling, augmentation and class weighting. AffectNet66 also uses weighted sampling; fine-tuning and DANN use labeled Domestic data. Those strategies are embodied in the supplied checkpoints rather than rerun by fusion, and they do not apply uniformly to every model. AffectNet66's inverse-frequency sampling plus inverse-frequency loss could double-compensate minority classes; its causal effect on transfer remains untested. Fusion itself applies a single layer of loss weighting.

## 9. Metrics and validation comparisons

### 9.1 Metric definitions

- **Accuracy:** correct predictions divided by sample count.
- **Macro Recall:** equal mean of seven class recalls, equivalent to balanced accuracy here.
- **Macro F1:** equal mean of per-class F1 values, rather than F1 computed from averaged precision/recall.
- **NLL:** negative log probability of the true class; lower is better.

Balanced MLP still reports ordinary Accuracy. `balanced=True` changes the training objective, not evaluation formulas.

### 9.2 All thirteen validation configurations

Values are percentages on 3,508 validation images, not test scores.

| Candidate | Accuracy | Macro F1 | Macro Recall |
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

The unweighted MLP has about 3.25 percentage points higher Accuracy, while the balanced MLP has about 0.47 points higher Macro F1. The configured goal prioritizes Macro F1 rather than maximum overall accuracy. With only 53 Disgust validation images and a single random seed, this small gap does not establish statistically stable superiority. Comparison candidates are not reselected on test scores, so the unweighted MLP's test accuracy is not established by this table.

## 10. Final test results and interpretation

### 10.1 Same-split comparison

The frozen model is evaluated on 3,557 retained test images. Values are percentages except NLL.

| Model | Accuracy | Macro F1 | Macro Recall | NLL |
|---|---:|---:|---:|---:|
| affectnet66 | 32.81 | 30.44 | 36.53 | 2.3590 |
| finetune96 | 51.36 | 44.80 | 48.74 | 1.8022 |
| dann | 53.11 | 46.62 | 51.49 | 1.6452 |
| raf85 | 40.99 | 37.06 | 39.67 | 1.7407 |
| **Balanced MLP fusion** | **59.04** | **52.11** | **57.55** | **1.1061** |

![Individual CNNs and fusion on the filtered test split](docs/fusion_test_comparison.png)

Relative to DANN, Accuracy increases by 5.93 percentage points, Macro F1 by 5.49 points and Macro Recall by approximately 6.05 points using unrounded scores. Correct predictions increase from 1,889 to 2,100, a net gain of 211. This is a same-protocol comparison rather than a comparison against source-domain identifiers. Lower NLL does not imply that explicit calibration was performed.

### 10.2 Per-class performance

| Class | Test count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Neutral | 625 | 57.95 | 60.64 | 59.27 |
| Happy | 876 | 89.17 | 81.74 | 85.29 |
| Sad | 589 | 46.10 | 53.14 | 49.37 |
| Surprise | 407 | 60.22 | 80.34 | 68.84 |
| Fear | 521 | 44.35 | 21.11 | 28.61 |
| Disgust | 55 | 14.35 | 60.00 | 23.16 |
| Anger | 484 | 55.50 | 45.87 | 50.23 |

Happy and Surprise perform relatively well. Fear has only 21.11% recall: 110 of 521 images are correct, while 149 are classified as Sad and 90 as Surprise. Disgust has 60.00% recall but only 14.35% precision: 33 of 55 true examples are correct, with 230 total Disgust predictions and 197 false positives. Loss balancing emphasizes minority classes without automatically resolving ambiguity or false alarms. Each evaluation saves `test_confusion.png` alongside its report.

### 10.3 Training/validation/test gap

Evaluating the saved head on cached features with Dropout disabled gives:

| Split | Accuracy |
|---|---:|
| train | 58.89% |
| val | 58.41% |
| test | 59.04% |

There is no large near-perfect-training versus poor-held-out gap. More MLP epochs are therefore not clearly the main bottleneck; feature separability, class bias, annotation and domain differences remain relevant. These observations do not prove optimality or rule out underfitting, noise or sample-selection effects. Multi-seed confidence intervals and training-size learning curves are not available.

### 10.4 Expert complementarity diagnostics

The [diagnostic summary](docs/fusion_document_diagnostics.json) describes the same cached test features:

- Fine-tune/DANN top-1 agreement is about 74.11%.
- Their binary correctness/error indicators have Pearson correlation about 0.693.
- At least one expert is top-1 correct on 73.63% of images.
- All experts are top-1 wrong on 938 images (26.37%); the MLP still correctly predicts 78 of them.

The MLP can exploit alternative class probabilities rather than merely choosing among four top-1 answers. Oracle expert selection using true labels is a post-hoc diagnostic, not a deployable result or a general upper bound for stacking. These diagnostics do not provide independent statistical significance or ablation evidence.

### 10.5 Domain shift and resolution

Source-domain performance does not establish transfer to another acquisition/annotation distribution. See the [cross-dataset bias study](https://arxiv.org/abs/1904.11150). Plausible mechanisms include crop/alignment, pose, background, lighting, color, resolution, class-prior differences, ambiguous expression boundaries and source weighting/sampling objectives. Output fusion also cannot recover visual information discarded by each CNN's seven-class projection.

AffectNet66 predicts Fear for 1,549 images and Disgust for 785, together about 65.62% of this test set. This demonstrates a target-domain prediction bias but does not isolate the contribution of domain shift or training weights.

A supplementary same-image source-domain check uses 16 AffectNet validation images per class (112 total). Accuracy is about 66.07% for both original images and images downsampled to 48x48, converted to grayscale and enlarged again. The small check does not establish that resolution is harmless, but does not support attributing the full transfer drop solely to resizing 48 to 224. Synthetic degradation does not reproduce all native FER2013 compression/crop conditions. Sampled local MMAFEDB images are also often 48x48; the dataset name alone does not establish higher resolution or cross-dataset independence.

## 11. Runtime, caching and reproducibility

### 11.1 Recorded environment

| Technology | Purpose | Recorded version |
|---|---|---|
| Python / PowerShell | Core implementation and Windows launcher | Python 3.10.14 |
| PyTorch / torchvision | CNNs, MLP, GPU and export | 2.3.0+cu121 / 0.18.0+cu121 |
| timm | Backbone construction | 1.0.24 |
| NumPy | Features and caches | 1.26.4 |
| Pillow / OpenCV | Decoding and resizing | 9.3.0 / 4.10.0.84 |
| scikit-learn | LR, weights and metrics | 1.7.2 |
| SciPy | SLSQP | 1.11.4 |
| SQLite / hashlib | Hash reuse and signatures | Python standard library |
| concurrent.futures / tqdm | Hash threads and progress | Standard library / 4.70.0 |
| Matplotlib | Confusion matrices and figures | 3.10.1 |
| ONNX / ONNX Runtime | Graph checking and inference | 1.17.0 / 1.22.0 |
| Gradio / RetinaFace | Demo and upstream face detection/alignment | Outside fusion-head training |

These are recorded experiment versions, not dependency-minimum guarantees. Hardware is an RTX 3060 Laptop with about 6 GB VRAM. See [requirements_cnn4.txt](requirements_cnn4.txt) for the installable dependency specification.

### 11.2 Integrity checks

Signatures include model metadata/weight SHA-256, ordered manifests and `PREPROCESS_VERSION`. Paths, labels, source keys, hashes, sizes and modification times participate through the manifest. Extraction verifies file metadata. Logit caches require `[N,7]` finite arrays; combined caches require `[N,28]`, nonnegative probabilities, unit-sum blocks and all seven classes. Changing weights, order, manifests or preprocessing invalidates reuse.

SQLite hash reuse assumes unchanged file size/time; it does not defend against deliberate metadata preservation or establish independence across unknown identities/crops.

### 11.3 Experiments and logs

Full runs use UTC+8 microsecond timestamps with unique collision suffixes. They save raw/resolved/training configurations, package/GPU information, model hashes, manifests, audits, exclusions, invocation logs, run status, epoch histories, candidates, final checkpoints, evaluation reports, confusion matrices and versioned exports.

Training a trained or partially trained run creates a separate experiment, reusing audited inputs when appropriate. JSON/cache publication uses temporary files and replacement. Exceptions and interruptions update run status; continuation can identify a terminated process and mark it `aborted`. Seed 42 aids repeatability, but all deterministic PyTorch algorithms are not forced, and bitwise reproducibility across hardware/library versions is not guaranteed.

## 12. ONNX export and demo interface

Implementation: [cnn4_export.py](cnn4_export.py), using the structural-check/ORT/numerical-comparison pattern of the [backbone exporter](../emotion_recognition/backbone_train/export_onnx.py).

### 12.1 Complete graph

```text
Normalized RGB faces [N,3,224,224]
  -> four frozen CNNs -> separate softmax
  -> concatenate [N,28] -> balanced MLP
  -> raw logits [N,7]
```

`torch.onnx.export` uses opset 17, FP32, evaluation mode, constant folding and dynamic batch only. Channels/spatial dimensions are fixed. The export embeds weights without external-data sidecars. It applies no FP16/INT8 quantization, distillation or unverified graph simplification.

### 12.2 External contract

| Property | Contract |
|---|---|
| Input name | `input` |
| Input type/shape | float32 `[N,3,224,224]` |
| Input preparation | RGB and ImageNet normalization outside the graph |
| Output name | `output` |
| Output type/shape | float32 `[N,7]` |
| Output meaning | Raw fusion logits |
| Class order | Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger |
| Demo model type | CNN |

The [demo CNN backend](../demo/combined/backend/expression_recognition.py) performs BGR-to-RGB conversion, resize, normalization and final softmax. Internal expert softmax constructs meta-features; final-head softmax must remain outside ONNX to avoid applying it twice. ONNX inference is independent of source `.pth` files; `CNN4Predictor` with a `.pth` bundle still requires all four source checkpoints.

### 12.3 Validation and publication

1. Require a balanced MLP and verify the four checkpoint hashes.
2. Write `best_model.pending.onnx`; run `onnx.checker` and embedded-weight checks.
3. Verify names, dtypes, fixed dimensions and dynamic batch.
4. Compare CPU PyTorch/ORT logits, probabilities and top-1 on random batches 1/2 and real validation-face batches 1/2/7.
5. Compare against sequential fusion to check probability-block order.
6. Call the actual demo backend's `predict_expression` with BGR inputs and check labels/probabilities.
7. When requested, check actual CUDA activation and numerical agreement, distinguishing unavailability from mismatch.
8. Publish the validated ONNX, contract, report and latest-export pointer.

The recorded CPU maximum logit error is about `4.77e-6`, with maximum probability error about `7.75e-7`, and real demo-backend checks pass. These are compatibility checks rather than a full ONNX test-set accuracy evaluation. CUDA numerical failure prevents publication; unavailable CUDA is recorded separately from a CPU pass.

The model is 289,580,302 bytes (289.58 MB / 276.17 MiB). One file still contains four backbones and their inference cost. The local artifact path is `runs/cnn4/20261027_123757_446601_FER2013/exports/20261027_150249_340431_balanced_mlp/best_model.onnx`, relative to `model_fusion/`.

```text
best_fusion.pth SHA-256
3df6f235ed2d6943caa9e62a7a1671c0e3a1b3e3cf6524fd2c431cd7115b7ae5

best_model.onnx SHA-256
95946a638f8c08e816742d7c9994a97c992e8db2feec17b34947dd0f61a97e16
```

## 13. GPU validation and integration boundaries

PyTorch CUDA availability and ORT CUDA/cuDNN library loading are separate. `get_available_providers()` alone does not establish active GPU inference; see the [ORT CUDA provider documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). Activate the chosen environment before launching so its runtime-library directories are available. Directly invoking an environment's Python executable is not always equivalent to activation.

Supplementary checks of the reported ONNX establish actual CUDA inference through the demo backend, CUDA convolution events and normal mixed placement of some lightweight shape operations on CPU. Strict FP32 batch-1/2 comparisons have maximum logit error about `2.86e-6` with matching classifications. The diagnostic environment has cuDNN 9.14.

With TF32 disabled and HEURISTIC convolution search, warmed-up single-image GPU inference is about 148 ms, compared with about 377 ms on CPU. A separate check using demo-default GPU settings measures about 79 ms per image. These configurations differ and are not one benchmark series. Measurements exclude detection, alignment, video decoding and UI overhead; they do not establish end-to-end video throughput or performance on other hardware/batches/power settings. Export reports and supplementary GPU checks are separate evidence sources; provider status must be read from the relevant report.

The exported graph is compatible with the CNN backend. The Gradio frontend loads selectable models from `evaluation/model_candidates.json`, including the Fusion entry at `models/fusion/best_model.onnx` when that file is available locally. The runtime dropdown switches classifiers while retaining the shared RetinaFace detector; see the [demo guide](../demo/combined/README.md#switching-expression-models). The image/logit contract uses `model_type=CNN`, `cnn_image_size=224`, canonical labels and the complete ONNX graph. The frontend does not construct 28-dimensional features or load four separate expert ONNX files.

## 14. Running and inspecting the experiment

With the Python environment activated, run from the repository root:

```powershell
# Audit, extract, compare candidates, train, evaluate and export.
.\model_fusion\run_cnn4.ps1 -Device cuda

# Export the recorded experiment without retraining.
.\model_fusion\run_cnn4.ps1 -Stage export -RunDir .\model_fusion\runs\cnn4\20261027_123757_446601_FER2013 -Device cuda

# Regression tests.
python -X utf8 -m unittest discover -s model_fusion -p test_cnn4.py -v
```

The stages are `check`, `prepare`, `extract`, `train`, `evaluate`, `export`, `predict` and default `all`. `-Smoke` is an engineering check; `-SkipExport` suppresses full-run automatic export. See the [README](README.md) for dependency setup, relative-path semantics, staged resumption and output layout, and the [development guide](FUSION_DEVELOPMENT_GUIDE.md) for maintenance contracts.

The following files are local experiment outputs under `runs/cnn4/20261027_123757_446601_FER2013/` relative to `model_fusion/`. Runs, datasets and weights are excluded from Git and must be available locally to reproduce or inspect full reports.

| Evidence | Run-relative path |
|---|---|
| Model paths/hashes | `models.json` |
| Effective training settings | `training_config.json` |
| Audit / exclusions | `data_audit.json`, `excluded.json` |
| Thirteen validation comparisons | `validation_report.json` |
| Unweighted MLP history | `histories/stack_mlp_balanced_False.json` |
| Balanced MLP history | `histories/stack_mlp_balanced_True.json` |
| Final test results | `test_report.json` |
| ONNX verification | `exports/20261027_150249_340431_balanced_mlp/export_report.json` |

Committed inspection entry points are [configuration](cnn4_config.json), [tests](test_cnn4.py), [figure generation](docs/build_fusion_document_assets.py) and [cached-feature diagnostics](docs/fusion_document_diagnostics.json). The diagnostic `source_run` is repository-root relative. The two committed PNGs can be regenerated from the local validation/test reports without training or inference.

Tests cover exclusions, conflicts, cross-split duplicates, LR probability equivalence, feature order, cross-run reuse, run isolation/logging, fixed final-model policy and dynamic ONNX contracts with small substitute CNNs. Real four-model export validation remains a separate export-stage requirement.

## Appendix A. Base-checkpoint fingerprints

The reported `models.json` records:

```text
affectnet66
aef72af739fb360d3a9b9f7d6c3d6dc06fcad5caf571a8e52af791f9c58b39b5

finetune96
48d53939ea25a1b37938c95d48fa557290f087b1696eba451aba7acc10df9605

dann
3561c612e2aa828f73d8f8094efb0570b05d14a3d6d456f483742c8c532a3e1a

raf85
12914511d9a7cf675426e243341c3c87eec8363f68adb842708158afd242d7c1
```

## Appendix B. Scope of the findings

The evidence supports improved Accuracy and Macro F1 over the individual CNNs under this local filtered FER2013 protocol, and complete ONNX compatibility with the existing CNN backend, including verified GPU inference in a correctly activated environment.

It does not establish universal accuracy on unseen datasets, the highest Accuracy among all fusion candidates, identity-leakage freedom, complete GPU placement of every operator, or demographic/cross-camera generalization. The current method does not include intermediate-feature fusion, end-to-end fine-tuning, distillation, quantization, temperature calibration or test-time adaptation. The 1,159-parameter head does not remove the deployment cost of four CNNs. Source-data provenance, expression ambiguity, low resolution and domain shift constrain interpretation of the final results.
