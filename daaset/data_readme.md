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
