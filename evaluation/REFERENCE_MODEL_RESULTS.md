# Project model results

The system is a multi-model facial-expression recognition system. The exported
CNN, DANN, YOLO and Fusion artifacts are deployable options; this table does not
select one final deployment model.

Fusion is the only added model and its result remains pending.

| System candidate | Model | Evaluation dataset/domain | Accuracy | Macro F1 | Macro Recall | Top-5 Accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cnn-rafdb-85` | CNN | RAF-DB | 85.0% | 77.0% | 76.2% | — |
| `cnn-65-8` | CNN | AffectNet | 66.0% | 66.0% | 66.0% | — |
| `cnn-finetune-96` | CNN fine-tune | Emotion-Domestic | 96.2% | 92.1% | 92.2% | — |
| `cnn-dann` | DANN | AffectNet source domain | 65.1% | 64.9% | 65.1% | — |
| `cnn-dann` | DANN | Emotion-Domestic target domain | 96.0% | 91.2% | 90.5% | — |
| `yolo-rafdb` | YOLO | RAF-DB | 88.1% | — | — | 99.5% |
| `yolo-affectnet-enhanced` | YOLO | AffectNet | 63.4% | — | — | 98.2% |
| `fusion` | Fusion | Pending | Pending | Pending | Pending | Pending |

The DANN source/target harmonic validation accuracy is 77.6%, and its
domain-classifier accuracy is 63.5%.

The common-split and latency measurements under `evaluation/results/` are
supplementary benchmarks and do not select a final deployment model.
