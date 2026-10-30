# Unified Model Evaluation (M5 P1)

This module evaluates YOLO and timm/CNN expression classifiers with the same dataset reader, class order and metric definitions. It follows the project order `Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger` and reports Accuracy, Macro Recall, Macro F1, per-class metrics, and raw/normalized confusion matrices.

The input must be one split directory containing all seven class folders. RAF-DB aliases such as `Happiness` and `Sadness` are accepted. Unsupported non-empty folders are rejected rather than silently ignored.

## YOLO

```powershell
python -m evaluation.cli `
  --backend yolo `
  --weights runs/yolo/rafdb/train/weights/best.pt `
  --data daaset/RAF-DB/test `
  --dataset-name RAF-DB-test `
  --output runs/evaluation/yolo-rafdb
```

## CNN

The architecture and dropout must match the checkpoint used during training.

```powershell
python -m evaluation.cli `
  --backend cnn `
  --weights runs/cnn/rafdb/models/best_model.pth `
  --architecture mobilenetv3_large_100 `
  --drop-rate 0.5 `
  --data daaset/RAF-DB/test `
  --dataset-name RAF-DB-test `
  --output runs/evaluation/cnn-rafdb
```

Standard timm checkpoints, training checkpoints containing `model_state_dict` or EMA weights, and DANN checkpoints containing a `backbone` are supported. For DANN evaluation, pass its timm backbone architecture.

## ONNX

Exported models that follow the project `(N, 3, H, W) -> (N, 7)` interface can
be evaluated directly:

```powershell
python -m evaluation.cli `
  --backend onnx `
  --weights models/expression.onnx `
  --data daaset/RAF-DB/test `
  --dataset-name RAF-DB-test `
  --output runs/evaluation/onnx-rafdb
```

Each run writes:

- `metrics.json`
- `per_class_metrics.csv`
- `predictions.csv`
- `confusion_matrix.csv` and `confusion_matrix.png`
- `confusion_matrix_normalized.csv` and `confusion_matrix_normalized.png`

Run the same command against another split or dataset to perform a cross-dataset test. Real results are only produced when the corresponding checkpoint and licensed dataset are available; the repository does not include either.

## Project model results (P3)

`REFERENCE_MODEL_RESULTS.md` records the CNN, DANN, YOLO and Fusion results.
The Fusion row reports its filtered FER2013 held-out test result. The common-split
results below are supplementary measurements and remain separate from this
reference table.

The reference table also records both AffectNet CNN checkpoints. The local
seven-candidate manifests include the EfficientNetV2-S export and the complete
Fusion export; they do not add the standalone ConvNeXt-Tiny checkpoint until its
local artifact path is available.

## Supplementary cross-dataset benchmark

After every candidate has been evaluated on the same datasets, copy
`model_candidates.example.json` to `model_candidates.json`, replace its paths,
and run:

```powershell
python -m evaluation.model_comparison `
  --manifest evaluation/model_candidates.json `
  --output runs/model-comparison
```

The generated table contains mean Accuracy, mean and worst-dataset Macro F1,
model size, median single-face latency and FPS. See
`MODEL_COMPARISON.md` for the non-fabrication rule and comparison policy. The
reported metric leader is descriptive only and is not a deployment decision.

The local seven-candidate matrix is recorded in `model_candidates.json`. After
the ignored model files and `runs/evaluation/matrix` reports are present, rerun
the reproducible comparison with:

```powershell
python -m evaluation.model_comparison `
  --manifest evaluation/model_candidates.json `
  --output evaluation/results/cross-dataset-benchmark
```

The checked-in report is a supplementary benchmark. AffectNet-val and
Emotion-Domestic-val may have participated in training decisions for some
models, so these cross-dataset values are kept separate from the reference results.
They are useful for analysis but do not determine model availability.

## GPU latency benchmark

The GPU manifest uses the same supplementary reports and comparison policy, but
remeasures single-image latency and FPS with every candidate explicitly assigned
to CUDA. Run 10 warm-up inferences followed by 100 measured inferences:

```powershell
python -m evaluation.model_comparison `
  --manifest evaluation/model_candidates_gpu.json `
  --output evaluation/results/gpu-benchmark `
  --warmup-runs 10 `
  --measured-runs 100
```

The ONNX adapter validates the active execution providers when CUDA is
explicitly requested. A missing CUDA runtime or provider raises an error rather
than silently recording CPU performance as a GPU benchmark.
