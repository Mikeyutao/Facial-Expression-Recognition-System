# Unified Model Evaluation (M5 P1)

This module evaluates YOLO and timm/CNN expression classifiers with the same dataset reader, class order and metric definitions. It follows the project order `Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger` and reports Accuracy, Macro Recall, Macro F1, per-class metrics, and raw/normalized confusion matrices.

The input must be one split directory containing all seven class folders. RAF-DB aliases such as `Happiness` and `Sadness` are accepted. Unsupported non-empty folders are rejected rather than silently ignored.

## YOLO

```bash
python -m evaluation.cli \
  --backend yolo \
  --weights runs/yolo/rafdb/train/weights/best.pt \
  --data daaset/RAF-DB/test \
  --dataset-name RAF-DB-test \
  --output runs/evaluation/yolo-rafdb
```

## CNN

The architecture and dropout must match the checkpoint used during training.

```bash
python -m evaluation.cli \
  --backend cnn \
  --weights runs/cnn/rafdb/models/best_model.pth \
  --architecture mobilenetv3_large_100 \
  --drop-rate 0.5 \
  --data daaset/RAF-DB/test \
  --dataset-name RAF-DB-test \
  --output runs/evaluation/cnn-rafdb
```

Standard timm checkpoints, training checkpoints containing `model_state_dict` or EMA weights, and DANN checkpoints containing a `backbone` are supported. For DANN evaluation, pass its timm backbone architecture.

Each run writes:

- `metrics.json`
- `per_class_metrics.csv`
- `predictions.csv`
- `confusion_matrix.csv` and `confusion_matrix.png`
- `confusion_matrix_normalized.csv` and `confusion_matrix_normalized.png`

Run the same command against another split or dataset to perform a cross-dataset test. Real results are only produced when the corresponding checkpoint and licensed dataset are available; the repository does not include either.
