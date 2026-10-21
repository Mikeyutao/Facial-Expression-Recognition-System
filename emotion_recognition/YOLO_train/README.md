# YOLO11 Expression Classifier

This module trains and runs an Ultralytics YOLO11 classification model (`yolo11m-cls` / `yolo11s-cls`, ImageNet-pretrained) on aligned face crops. It is one of the expression classifiers in the system pipeline:

```text
image / video / webcam
  -> RetinaFace detection + five landmarks   (Pytorch_Retinaface/)
  -> five-point alignment, 224x224 crop
  -> expression classifier                   (this module, or the transfer-learning CNN)
  -> seven-class probabilities in the project order
```

## Contents

| Path | Purpose |
| --- | --- |
| `labels.py` | Project class order, dataset folder-name aliases, and conversion of YOLO outputs to the project order |
| `configs/rafdb.yaml` | Training settings for RAF-DB |
| `configs/affectnet.yaml` | Training settings for AffectNet |
| `train.py` | Baseline training from a configuration file |
| `val.py` | Top-1 / Top-5 evaluation on the `val` and `test` splits |
| `infer.py` | Expression probabilities for face images in the project order |
| `losses.py` | Focal loss, inverse-frequency class weights, and sampler weights |
| `trainer.py` | Ultralytics classification trainer with weighted sampling and a configurable loss |
| `configs/emotion_domestic.yaml` | Training settings for Emotion-Domestic |
| `configs/ablation/*.yaml` | Class-imbalance ablation on Emotion-Domestic |
| `export.py` | ONNX export with the shared CNN/ONNX model interface |
| `experiments.py` | Experiment command plan and result tables for the ablation and cross-dataset tests |

Full evaluation metrics come from the shared `evaluation/` module. The batch prediction interface used by the backend runner is `evaluation.predictors.YoloPredictor`, which wraps `infer.predict_probs`.

## Usage

Run the commands from the repository root. Relative paths are resolved against the repository root.

Train with a configuration file. Command-line options (`--model`, `--data`, `--project`, `--name`, `--epochs`, `--batch`, `--imgsz`, `--device`, `--workers`, `--patience`) override the file:

```bash
python -m emotion_recognition.YOLO_train.train --config emotion_recognition/YOLO_train/configs/rafdb.yaml --device 0
```

Runs are written to `runs/yolo/<dataset>/train_<timestamp>/`, with the best checkpoint at `weights/best.pt`. The pretrained model named in the configuration (`yolo11m-cls.pt`) is downloaded by Ultralytics on first use.

Evaluate a checkpoint on one or more splits:

```bash
python -m emotion_recognition.YOLO_train.val --weights runs/yolo/rafdb/<run>/weights/best.pt --data daaset/RAF-DB --split val test
```

AffectNet and Emotion-Domestic currently have no `test` split; the script reports the split folders it found instead of failing inside Ultralytics.

Predict one aligned face image:

```bash
python -m emotion_recognition.YOLO_train.infer --weights runs/yolo/rafdb/<run>/weights/best.pt --image face.jpg
```

From Python, `predict_probs` accepts image paths or aligned BGR arrays from `align_face` and returns an `(N, 7)` array in the project order:

```python
from emotion_recognition.YOLO_train.infer import load_model, predict_probs

model = load_model("runs/yolo/rafdb/<run>/weights/best.pt")
probs = predict_probs(model, [aligned_face])
```

## Class-imbalance training

The training sets are strongly imbalanced (Emotion-Domestic: about 24,000 `Happy` against 1,600 `Fear` images). An optional `imbalance` block in a configuration selects how training compensates:

```yaml
imbalance:
  sampler: true          # WeightedRandomSampler with inverse class-frequency weights
  loss: focal_weighted   # ce | weighted_ce | focal | focal_weighted
  focal_gamma: 2.0
  label_smoothing: 0.0
```

| `loss` | Definition |
| --- | --- |
| `ce` | Cross-entropy (Ultralytics default) |
| `weighted_ce` | Cross-entropy with inverse-frequency class weights, normalized to a mean of 1 |
| `focal` | Focal loss, `(1 - p_t)^gamma * CE` |
| `focal_weighted` | Focal loss with the same class weights |

Focal loss, class weights, and sampler weights use the same definitions as the CNN branch (`emotion_recognition/backbone_train/train_2.py`). Class counts are taken from the training split in the YOLO class-ID order, so the weights line up with the model outputs. Without an `imbalance` block, training uses the standard Ultralytics trainer. Imbalance training supports one device only.

The same options are available on the command line (`--loss`, `--sampler` / `--no-sampler`, `--focal-gamma`):

```bash
python -m emotion_recognition.YOLO_train.train --config emotion_recognition/YOLO_train/configs/emotion_domestic.yaml --loss focal --sampler --device 0
```

### Ablation

`configs/ablation/` holds five configurations that inherit `emotion_domestic.yaml` through `base:` and change only the `imbalance` block:

| Config | Sampler | Loss |
| --- | --- | --- |
| `ce.yaml` | no | `ce` |
| `weighted_ce.yaml` | no | `weighted_ce` |
| `sampler.yaml` | yes | `ce` |
| `focal.yaml` | no | `focal` (gamma 2) |
| `focal_weighted.yaml` | no | `focal_weighted` (gamma 2) |

Train each configuration, then evaluate every checkpoint on the same split with the shared evaluation module, which reports Accuracy, Macro Recall, Macro F1, per-class metrics, and confusion matrices:

```bash
python -m emotion_recognition.YOLO_train.train --config emotion_recognition/YOLO_train/configs/ablation/focal.yaml --device 0
python -m evaluation.cli --backend yolo --weights runs/yolo/ablation/focal/weights/best.pt --data daaset/Emotion-Domestic/val --dataset-name Emotion-Domestic-val --output runs/evaluation/yolo-ablation-focal
```

Macro F1 and per-class recall are the main comparison metrics, because accuracy is dominated by the majority classes. Cross-dataset results are obtained by pointing `--data` at another dataset's split.

## ONNX export

A plain Ultralytics ONNX export expects RGB input scaled to `[0, 1]` and returns probabilities in alphabetical folder order. `export.py` wraps the network so the ONNX model follows the same interface as the CNN models and the shared ONNX backend (`evaluation.predictors.OnnxPredictor`):

| | Convention |
| --- | --- |
| Input `input` | float32 RGB `(N, 3, 224, 224)`, ImageNet mean/std normalized |
| Output `output` | `(N, 7)` probabilities in the project class order |
| Batch | dynamic |

```bash
python -m emotion_recognition.YOLO_train.export --weights runs/yolo/rafdb/baseline/weights/best.pt
```

The model is written next to the checkpoint (`best.onnx`) unless `--output` is given. After export, the script compares ONNX Runtime and PyTorch outputs on random inputs, and on `--verify-images` if given, and fails if they differ by more than `1e-4`.

The exported model runs in the backend runner without any YOLO-specific code:

```bash
python -m demo.combined.backend.runner --mode image --input face.jpg --output runs/inference/result.jpg --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth --expression-backend onnx --expression-weights runs/yolo/rafdb/baseline/weights/best.onnx
```

The `.pt` checkpoint can be used directly with `--expression-backend yolo`.

## Experiments

`experiments.py plan` prints every training, evaluation, and export command with fixed run names; `experiments.py summarize` collects the `evaluation.cli` reports into tables:

```bash
python -m emotion_recognition.YOLO_train.experiments plan --device 0
python -m emotion_recognition.YOLO_train.experiments summarize
```

The plan covers:

- the five class-imbalance ablations on Emotion-Domestic, evaluated on `daaset/Emotion-Domestic/val`;
- a 3x3 cross-dataset test: baselines trained on AffectNet, RAF-DB, and Emotion-Domestic, each evaluated on `daaset/AffectNet/val`, `daaset/RAF-DB/test`, and `daaset/Emotion-Domestic/val` (AffectNet and Emotion-Domestic have no separate test split). The `ce` ablation uses the Emotion-Domestic baseline settings, so its weights serve as that baseline;
- ONNX export of the three baselines.

`summarize` writes `results/README.md` (ablation table with per-class recall, cross-dataset Macro F1 and Accuracy matrices), CSV versions of each table, and the normalized confusion matrices under `results/figures/`. Experiments that have not been run are shown as `-` and listed on the console. Ultralytics appends a number to a run name that already exists (for example `baseline2`); remove or rename old runs before repeating an experiment.

## Data layout

Ultralytics classification expects an ImageFolder layout with one directory per class in each split:

```text
daaset/RAF-DB/
├── train/
│   ├── Anger/
│   ├── Disgust/
│   └── ...
├── val/
└── test/
```

The split directories must be named `train`, `val`, and `test`. Data paths in the configuration files are relative to the repository root and follow the layout in `daaset/data_readme.md`. Datasets are not part of the repository.

## Class order

The project order defined in `daaset/data_readme.md` is:

| Class ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Label | Neutral | Happy | Sad | Surprise | Fear | Disgust | Anger |

Ultralytics assigns class IDs from the sorted folder names instead, for example `Anger=0, Disgust=1, Fear=2, Happy=3, Neutral=4, Sad=5, Surprise=6`. The source datasets also spell some classes differently (`Happiness` and `Sadness` in RAF-DB, lower-case names and `angry` in MMAFEDB).

Always convert YOLO outputs before passing them to other components:

```python
from emotion_recognition.YOLO_train.labels import CLASS_NAMES, reorder_probs

result = model.predict(face)[0]
probs = reorder_probs(result.probs.data.cpu().numpy(), model.names)
label = CLASS_NAMES[probs.argmax()]
```

`reorder_probs` accepts a single `(7,)` vector or an `(N, 7)` batch and raises an error if the model classes do not match the seven project labels.

## Training settings

The configuration files reproduce the best settings reported in the thesis (Table 4.1):

| Setting | RAF-DB | AffectNet |
| --- | --- | --- |
| model | yolo11m-cls | yolo11m-cls |
| epochs / batch / imgsz | 120 / 96 / 320 | 50 / 128 / 224 |
| optimizer / lr0 | AdamW / 0.002 | AdamW / 0.0007 |
| cos_lr / warmup_epochs | on / 10 | on / 5 |
| dropout | 0.05 | 0.15 |
| auto_augment | RandAugment | RandAugment |
| degrees / scale / translate / shear | 0 / 0.25 / 0.1 / 0 | 8 / 0.15 / 0.1 / 5 |
| mixup / erasing | 0 / 0.2 | 0.1 / 0.4 |
| hsv_h / hsv_s / hsv_v | 0.015 / 0.4 / 0.4 | 0.015 / 0.7 / 0.4 |

The keys use Ultralytics argument names. Ultralytics' classification augmentation pipeline does not apply every detection-oriented argument (for example `degrees`, `shear`, and `mixup`); they are kept so the configuration matches the reported experiment.

Model weights and training runs (`runs/`) are not committed.
