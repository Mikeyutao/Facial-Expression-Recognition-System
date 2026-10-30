# Project model results

The system is a multi-model facial-expression recognition system. The exported
CNN, DANN, YOLO and Fusion artifacts are deployable options; this table does not
select one final deployment model.

The Fusion result uses the filtered FER2013 held-out test split. Comparisons
with its four component experts use that same split; results from the original
training domains remain separate.

| System candidate | Model | Evaluation dataset/domain | Accuracy | Macro F1 | Macro Recall | Top-5 Accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cnn-65-8` | CNN / EfficientNetV2-S | AffectNet | 65.86% | 65.72% | 65.86% | — |
| `cnn-affectnet-convnext` | CNN / ConvNeXt-Tiny | AffectNet | 66.03% | 65.97% | 66.03% | — |
| `cnn-rafdb-85` | CNN / MobileNetV3-Large | RAF-DB | 85.01% | 77.05% | 76.29% | — |
| `cnn-finetune-96` | CNN fine-tune / EfficientNetV2-S | Emotion-Domestic | 96.18% | 92.12% | 92.27% | — |
| `cnn-dann` | DANN / EfficientNetV2-S | AffectNet source domain | 65.09% | 64.90% | 65.09% | — |
| `cnn-dann` | DANN / EfficientNetV2-S | Emotion-Domestic target domain | 95.96% | 91.15% | 90.54% | — |
| `yolo-rafdb` | YOLO | RAF-DB | 88.1% | — | — | 99.5% |
| `yolo-affectnet-enhanced` | YOLO | AffectNet | 63.4% | — | — | 98.2% |
| `fusion` | Four-CNN probability fusion | Filtered FER2013 held-out test | 59.04% | 52.11% | 57.55% | — |

The DANN source/target harmonic validation accuracy is 77.56%, and its
domain-classifier accuracy is 63.5%.

The filtered FER2013 split contains 26,912 training, 3,508 validation and
3,557 test images. Fusion selected epoch 44 by validation Macro F1 and stopped
at epoch 56. On the same test images, it improved over the strongest component
expert, DANN, by 5.93 percentage points in Accuracy, 5.49 points in Macro F1
and 6.05 points in Macro Recall.

The common-split and latency measurements under `evaluation/results/` are
supplementary benchmarks and do not select a final deployment model.

The runtime manifests contain the seven artifacts currently installed at the
standard local paths. The additional AffectNet ConvNeXt-Tiny row records the
component checkpoint used by Fusion; it is not added to those manifests until
a standalone local checkpoint or export path is available.
