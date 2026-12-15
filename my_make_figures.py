#!/usr/bin/env python3
"""Generate all figures used in the FMA/TabPFN study.

The active figures used by ``manuscript1.docx`` are:

* ``fig1_tabpfn_vs_best_tree.png`` -- TabPFN-3.5 against the strongest
  tree-based model on each single-label feature set.
* ``fig2_best_models.png``          -- best single-label and multi-label
  accuracy of every model family.
* ``fig3_statistical_tests.png``    -- paired accuracy differences with
  95% bootstrap confidence intervals.

Two intermediate/legacy figures are also reproduced for completeness:

* ``fig1_tabpfn_vs_xgb_single.png`` -- intermediate TabPFN vs XGBoost version.
* ``fig1_xgb_feature_sets.png``     -- legacy XGBoost-only feature-set chart.
* ``fig2_model_comparison.png``     -- legacy chart from the earlier
  XGBoost/ensemble-focused study.  It is kept only because the PNG exists in
  the project; it is not used by the current manuscript.

Run from the project root:

    python my_make_figures.py

All outputs are written to ``figures/`` at 600 dpi.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / 'figures'
FIG_DIR.mkdir(exist_ok=True)

SINGLE_SCORES = ROOT / 'my_ml_scores_single.csv'
MULTI_SCORES = ROOT / 'my_ml_scores_multi.csv'
STATS_JSON = ROOT / 'my_statistic_tests_results.json'

SINGLE_BASELINE = 63.39   # SVCrbf, mfcc/contrast/centroid
MULTI_BASELINE = 14.50    # MLP1, mfcc/contrast/chroma/centroid/tonnetz
TREE_SINGLE = ['XGB', 'CatBoost', 'LGBM', 'HGB', 'ET']
TREE_MULTI = ['XGB', 'CatBoost', 'LGBM', 'ET']

TEAL = '#2a9d8f'
ORANGE = '#e76f51'
BLUE = '#8d99ae'
GREY = '#bdbdbd'

plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def _save(fig, name):
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
    print('wrote', path)


def _load_scores():
    if not SINGLE_SCORES.exists() or not MULTI_SCORES.exists():
        raise SystemExit(
            'Missing score files. Run my_machine_learning.py first.')
    single = pd.read_csv(SINGLE_SCORES, index_col=0)
    multi = pd.read_csv(MULTI_SCORES, index_col=0)
    return single, multi


def make_fig1_tabpfn_vs_best_tree(single):
    """Current manuscript Fig 1: TabPFN vs the best tree model per set."""
    best_tree = single[TREE_SINGLE].max(axis=1)
    d = single.assign(best_tree=best_tree).sort_values('TabPFN')
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y + 0.2, d['TabPFN'] * 100, height=0.38,
            color=TEAL, label='TabPFN-3.5')
    ax.barh(y - 0.2, d['best_tree'] * 100, height=0.38,
            color=BLUE, label='Best tree-based model')
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=7.5)
    ax.set_xlabel('Test accuracy (%)')
    ax.set_xlim(0, 70)
    ax.grid(axis='x', alpha=0.25)
    ax.legend(frameon=False, loc='lower right')
    _save(fig, 'fig1_tabpfn_vs_best_tree.png')


def make_fig1_tabpfn_vs_xgb_single(single):
    """Intermediate version of Fig 1: TabPFN vs XGBoost only."""
    d = single.sort_values('TabPFN')
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y + 0.2, d['TabPFN'] * 100, height=0.38,
            color=TEAL, label='TabPFN-3.5')
    ax.barh(y - 0.2, d['XGB'] * 100, height=0.38,
            color=ORANGE, label='XGBoost')
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=7.5)
    ax.set_xlabel('Test accuracy (%)')
    ax.set_xlim(0, 70)
    ax.grid(axis='x', alpha=0.25)
    ax.legend(frameon=False, loc='lower right')
    _save(fig, 'fig1_tabpfn_vs_xgb_single.png')


def make_fig1_xgb_feature_sets(single):
    """Legacy figure: XGBoost single-label accuracy by feature set."""
    d = single['XGB'].sort_values(ascending=True)
    y = np.arange(len(d))
    best = d.idxmax()

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [ORANGE if name == best else '#1f77b4' for name in d.index]
    ax.barh(y, d.values * 100, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=8)
    ax.set_xlabel('Test accuracy (%)')
    ax.set_title('XGBoost single-label accuracy by feature set')
    ax.axvline(SINGLE_BASELINE, color='#2a9d8f', linestyle='--',
               label='Best baseline SVCrbf ({:.2f}%)'.format(SINGLE_BASELINE))
    ax.legend(frameon=False, loc='lower right')

    for yi, value in zip(y, d.values * 100):
        ax.text(value + 0.3, yi, '{:.2f}'.format(value), va='center',
                fontsize=7)
    ax.set_xlim(35, max(66, d.max() * 100 + 3))
    ax.grid(axis='x', alpha=0.25)
    _save(fig, 'fig1_xgb_feature_sets.png')


def make_fig2_best_models(single, multi):
    """Current manuscript Fig 2: best accuracy per model, both tasks."""
    single_best = {
        'TabPFN-3.5': single['TabPFN'].max() * 100,
        'SVCrbf': SINGLE_BASELINE,
        'CatBoost': single['CatBoost'].max() * 100,
        'LightGBM': single['LGBM'].max() * 100,
        'XGBoost': single['XGB'].max() * 100,
        'HGB': single['HGB'].max() * 100,
        'ExtraTrees': single['ET'].max() * 100,
    }
    multi_best = {
        'TabPFN-3.5': multi['TabPFN'].max() * 100,
        'MLP1': MULTI_BASELINE,
        'CatBoost': multi['CatBoost'].max() * 100,
        'LightGBM': multi['LGBM'].max() * 100,
        'XGBoost': multi['XGB'].max() * 100,
        'ExtraTrees': multi['ET'].max() * 100,
    }

    single_best = dict(sorted(single_best.items(),
                              key=lambda item: item[1], reverse=True))
    multi_best = dict(sorted(multi_best.items(),
                             key=lambda item: item[1], reverse=True))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [
        (axes[0], single_best, 'Single-label (16 genres)', 70),
        (axes[1], multi_best, 'Multi-label (151 genres)', 18),
    ]
    for ax, data, title, ymax in panels:
        names = list(data)
        values = [data[name] for name in names]
        colors = [TEAL] + [GREY] * (len(names) - 1)
        bars = ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel('Best test accuracy (%)')
        ax.set_ylim(0, ymax)
        ax.grid(axis='y', alpha=0.25)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5,
                    '{:.2f}'.format(value), ha='center', fontsize=7)
    _save(fig, 'fig2_best_models.png')


def make_fig2_model_comparison_legacy():
    """Legacy figure from the earlier XGBoost/ensemble-focused study.

    The ensemble results (XGB+SVCrbf = 63.47%, XGB+MLP1 = 14.85%) are not part
    of the current TabPFN-focused pipeline.  This function exists only to
    reproduce the PNG that is still present in the project.
    """
    values = {
        'single': [('XGBoost', 63.35, '#1f77b4'),
                   ('SVCrbf\n(best single)', 63.39, '#1b9e77'),
                   ('XGB+SVCrbf\n(ensemble)', 63.47, '#d95f02')],
        'multi': [('XGBoost', 14.03, '#1f77b4'),
                  ('MLP1\n(best single)', 14.50, '#1b9e77'),
                  ('XGB+MLP1\n(ensemble)', 14.85, '#d95f02')],
    }
    limits = {'single': (55, 66), 'multi': (10, 17)}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [('single', 'Single-label'), ('multi', 'Multi-label')]
    for ax, (key, title) in zip(axes, panels):
        items = values[key]
        names = [item[0] for item in items]
        scores = [item[1] for item in items]
        colors = [item[2] for item in items]
        bars = ax.bar(range(len(scores)), scores, color=colors)
        ax.set_xticks(range(len(scores)))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel('Test score (%)')
        ax.set_ylim(*limits[key])
        ax.grid(axis='y', alpha=0.3)
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, score + 0.1,
                    '{:.2f}'.format(score), ha='center', fontsize=8)
    _save(fig, 'fig2_model_comparison.png')


def make_fig3_statistical_tests():
    """Current manuscript Fig 3: paired differences with 95% CIs."""
    if not STATS_JSON.exists():
        print('skipping fig3: missing', STATS_JSON)
        return

    data = json.loads(STATS_JSON.read_text())
    single = data.get('tabpfn_vs_best_single')
    multi = data.get('tabpfn_vs_best_multi')
    if single is None:
        print('skipping fig3: missing tabpfn_vs_best_single')
        return

    rows = [('Single-label\nTabPFN vs SVCrbf', single)]
    if multi is not None:
        rows.append(('Multi-label\nTabPFN vs MLP1', multi))

    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    for i, (label, result) in enumerate(rows):
        diff = result['difference'] * 100
        low = result['difference_ci95_low'] * 100
        high = result['difference_ci95_high'] * 100
        p_value = result['mcnemar_exact_p']
        color = TEAL if p_value < 0.05 else BLUE
        ax.errorbar(diff, i, xerr=[[diff - low], [high - diff]],
                    fmt='o', color=color, capsize=5, lw=2, ms=7)
        ax.text(high + 0.18, i,
                '{:+.2f} pp\np={:.4f}'.format(diff, p_value),
                va='center', fontsize=8, color=color)

    ax.axvline(0, color='black', lw=0.8, linestyle='--')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row[0] for row in rows], fontsize=8)
    ax.set_xlabel('Accuracy difference (percentage points), 95% CI')
    ax.set_xlim(-1.5, 5.0)
    # Leave enough vertical padding so the two-line annotations on the
    # bottom row stay clear of the x-axis.
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.grid(axis='x', alpha=0.25)
    _save(fig, 'fig3_statistical_tests.png')


def main():
    single, multi = _load_scores()
    make_fig1_tabpfn_vs_best_tree(single)
    make_fig1_tabpfn_vs_xgb_single(single)
    make_fig1_xgb_feature_sets(single)
    make_fig2_best_models(single, multi)
    make_fig2_model_comparison_legacy()
    make_fig3_statistical_tests()


if __name__ == '__main__':
    main()