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

Full evaluation metrics come from the shared `evaluation/` module. ONNX export and the batch prediction interface are added in a later stage.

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
