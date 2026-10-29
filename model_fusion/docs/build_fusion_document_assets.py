"""Rebuild documentation figures from the frozen FER2013 experiment reports.

This does not run inference, training, model selection or modify experiment data.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FUSION_ROOT = Path(__file__).resolve().parents[1]
RUN = FUSION_ROOT / 'runs' / 'cnn4' / '20261027_123757_446601_FER2013'
OUTPUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    validation = read(RUN / 'validation_report.json')
    report = read(RUN / 'test_report.json')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for name, color, label in [('stack_mlp/balanced=False', '#dc853b', 'Natural MLP'),
                                ('stack_mlp/balanced=True', '#117d83', 'Class-balanced MLP')]:
        trial = next(t for t in validation['trials'] if t['name'] == name)
        history = read(RUN / trial['history_file'])
        best = max(history, key=lambda item: item['val_macro_f1'])
        for ax, key, title in zip(axes, ['val_accuracy', 'val_macro_f1'],
                                  ['Validation accuracy', 'Validation macro-F1']):
            ax.plot([h['epoch'] for h in history], [h[key] * 100 for h in history],
                    color=color, label=label, linewidth=2)
            ax.scatter(best['epoch'], best[key] * 100, color=color, s=45, zorder=4)
            ax.set(title=title, xlabel='Epoch', ylabel='Percent (%)', xlim=(1, 100))
            ax.grid(axis='y', alpha=0.2)
    axes[0].legend(loc='lower right')
    axes[1].legend(loc='lower right')
    fig.suptitle('FER2013 fusion training: validation curves\n'
                 'Dots mark checkpoints selected by macro-F1: natural epoch 97; balanced epoch 44')
    fig.savefig(OUTPUT / 'fusion_validation_curves.png', dpi=160)
    plt.close(fig)

    labels = ['AffectNet66', 'Fine-tune96', 'DANN', 'RAF85', 'Balanced MLP\nfusion']
    models = [report['base_models'][key] for key in ['affectnet66', 'finetune96', 'dann', 'raf85']]
    models.append(report['selected_fusion'])
    positions = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(11, 5.7), constrained_layout=True)
    for delta, key, title, color in [(-0.19, 'accuracy', 'Accuracy', '#117d83'),
                                    (0.19, 'macro_f1', 'Macro-F1', '#5966a9')]:
        bars = ax.bar(positions + delta, [m[key] * 100 for m in models], 0.36,
                      label=title, color=color)
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)
    ax.set(xticks=positions, xticklabels=labels, ylim=(0, 70), ylabel='Percent (%)',
           title=f"Filtered FER2013 test set (N = {report['n']:,})\n"
                 'Final fusion selected on validation, not on test')
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left')
    fig.savefig(OUTPUT / 'fusion_test_comparison.png', dpi=160)
    plt.close(fig)
    print('Documentation figures written to:', OUTPUT)


if __name__ == '__main__':
    main()
