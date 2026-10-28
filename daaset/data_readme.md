# Dataset Guide

This directory documents the datasets used by the facial-expression recognition system. The datasets themselves are not included in this repository because their licenses and access conditions must be respected.

## Datasets

### AffectNet

AffectNet is a large facial-expression dataset collected from images in the wild. It contains substantial variation in lighting, pose, occlusion, image quality, and class frequency. The project uses it as the main large-scale source domain for training and evaluation.

The original AffectNet annotations include additional categories such as `Contempt`, `None`, `Uncertain`, and `Non-Face`. Those categories are excluded from this project's seven-class task.

### RAF-DB

RAF-DB is an in-the-wild facial-expression dataset with seven basic-expression labels. It is used for independent training, comparison experiments, and cross-dataset evaluation.

### Emotion-Domestic

Emotion-Domestic is used as the local target-domain dataset for fine-tuning and domain-adaptation experiments. Only samples that can be mapped unambiguously to the common seven-class label space are used.

## Unified seven-class label order

All training, evaluation, export, and inference components must use the following zero-based order:

| Class ID | Label |
| ---: | --- |
| 0 | Neutral |
| 1 | Happy |
| 2 | Sad |
| 3 | Surprise |
| 4 | Fear |
| 5 | Disgust |
| 6 | Anger |

This order is part of the model interface. Changing it without updating every training and inference component will produce incorrect predictions even if the program still runs.

## Expected local data layout

Raw and processed data should remain outside version control. A typical local layout is:

```text
daaset/
├── AffectNet/
│   ├── train/
│   ├── val/
│   └── test/
├── RAF-DB/
│   ├── train/
│   ├── val/
│   └── test/
└── Emotion-Domestic/
    ├── train/
    ├── val/
    └── test/
```

Each split should contain only authorized data. Keep the held-out test split separate from model selection and hyperparameter tuning. When identity metadata is available, use subject-disjoint splits to reduce identity leakage.

## Test data configuration

`test_data_config.json` records the repository-relative test path, source folder
names, and fixed class order for AffectNet, RAF-DB, and Emotion-Domestic. It
does not contain dataset images or machine-specific absolute paths. RAF-DB's
`Happiness` and `Sadness` folders are explicitly mapped to the project labels
`Happy` and `Sad`; the lower-case Emotion-Domestic folders and `angry` alias
are also mapped explicitly.

Inspect a configuration without accessing dataset images:

```bash
python -m daaset.data_management.test_data_config --dataset raf-db
```

After placing an authorized dataset at its configured path, validate that all
seven class folders exist, contain supported images, and follow the model's
class-ID order:

```bash
python -m daaset.data_management.test_data_config \
  --dataset raf-db \
  --validate-data
```

Use the ordered `class_folders` values when a data loader must traverse source
folders. Do not derive model class IDs from alphabetical directory order.

## Cross-dataset input consistency

Run the P3 consistency check after editing a dataset configuration or before a
cross-dataset evaluation:

```bash
python -m daaset.data_management.dataset_consistency
```

The command verifies that the M1 dataset configuration, the shared YOLO label
mapping, and the unified evaluation reader use the same class IDs and supported
image extensions. By default it checks configuration only, so licensed dataset
files are not required. To inspect locally available test folders and compare
the samples discovered by both readers, add `--validate-data`:

```bash
python -m daaset.data_management.dataset_consistency --validate-data
```

Use repeated `--dataset` options to check a subset, for example
`--dataset affectnet --dataset raf-db`.

## Local evaluation split provenance

The team's licensed backup archive uses source folder names that do not always
describe the split's final local mount point.  For the current local evaluation
setup:

- `daaset/RAF-DB/test` contains the archive's `RAF-DB/val` files named
  `test_*_aligned.jpg`; these are the 3,068-image RAF-DB test partition.
- `daaset/AffectNet/test` contains the archive's `AffectNet_2026/val` partition
  (500 images per class).
- `daaset/Emotion-Domestic/test` contains the archive's
  `emotion-domestic/val` partition, with `Anger` normalized to the configured
  `angry` folder alias.

Reports must preserve the source split names, for example `AffectNet-val` and
`Emotion-Domestic-val`.  A validation partition is suitable for final testing
only when it was not used for model selection, early stopping, threshold
selection, or hyperparameter tuning.

## Annotation and preprocessing notes

- AffectNet provides face bounding boxes and 68 facial landmarks for annotated samples.
- The preprocessing pipeline retains the seven labels listed above and removes unsupported or ambiguous labels.
- Face crops are aligned from facial landmarks when valid landmarks are available; failed alignment cases fall back to the documented crop-and-resize procedure.
- Class counts, exclusions, failed samples, split boundaries, and preprocessing settings should be recorded for reproducibility.
- Dataset images, face crops, and private annotations must not be committed unless their licenses explicitly permit redistribution.

## Strengths and limitations

- AffectNet provides scale and realistic visual diversity, but it is strongly imbalanced and contains noisy labels.
- RAF-DB provides a useful seven-class comparison set, but its capture and annotation distribution differs from AffectNet.
- Emotion-Domestic supports target-domain experiments, but results should not be generalized beyond the available population and capture conditions.

The expression labels describe visible facial appearance. They must not be treated as reliable measurements of a person's internal emotional state or used as the sole basis for high-stakes decisions.
