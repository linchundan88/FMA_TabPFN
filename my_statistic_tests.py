#!/usr/bin/env python3
"""Statistical comparison of TabPFN-3.5 against the previous best models.

Single-label:
    TabPFN-3.5 on the 287-dim feature set
    (mfcc/contrast/chroma/centroid/zcr) vs SVCrbf on its original best
    196-dim feature set (mfcc/spectral_contrast/spectral_centroid).

Multi-label:
    TabPFN-3.5 on the 287-dim feature set
    (mfcc/contrast/chroma/centroid/zcr) vs MLP1 on the 322-dim feature set
    (mfcc/contrast/chroma/centroid/tonnetz).

Both comparisons use McNemar's exact test on paired per-sample correctness and
a paired bootstrap confidence interval for the accuracy difference.
"""

import json
import os
import time

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.neural_network import MLPClassifier
from sklearn.utils import shuffle
from sklearn.preprocessing import (LabelEncoder, MultiLabelBinarizer,
                                   StandardScaler)
from sklearn.svm import SVC

import utils

# The multi-label test needs the multi-label TabPFN builder and full data.
os.environ.setdefault('ML_TABPFN_MULTI', '1')
os.environ.setdefault('ML_TABPFN_SUBSAMPLE', '0')
import my_TabPFN  # noqa: E402  (must follow the environment setup)

ROOT = '/disk_code/code/fma_modified'
os.chdir(ROOT)

RANDOM_STATE = 42
N_BOOTSTRAP = 5000
FEATURE_SET_SINGLE = [
    'mfcc', 'spectral_contrast', 'chroma_cens',
    'spectral_centroid', 'zcr',
]
FEATURE_SET_SINGLE_BEST = [
    'mfcc', 'spectral_contrast', 'spectral_centroid',
]
FEATURE_SET_MULTI = [
    'mfcc', 'spectral_contrast', 'chroma_cens',
    'spectral_centroid', 'zcr',
]
FEATURE_SET_MULTI_BEST = [
    'mfcc', 'spectral_contrast', 'chroma_cens',
    'spectral_centroid', 'tonnetz',
]


def load_single(feature_set):
    tracks = utils.load(os.path.join(ROOT, 'data/fma_metadata/tracks.csv'))
    features = utils.load(os.path.join(ROOT, 'data/fma_metadata/features.csv'))
    subset = tracks.index[tracks['set', 'subset'] <= 'medium']
    tracks = tracks.loc[subset]
    features = features.loc[subset]

    train = tracks.index[tracks['set', 'split'] == 'training']
    val = tracks.index[tracks['set', 'split'] == 'validation']
    test = tracks.index[tracks['set', 'split'] == 'test']

    enc = LabelEncoder()
    y_train = enc.fit_transform(tracks.loc[train, ('track', 'genre_top')])
    y_val = enc.transform(tracks.loc[val, ('track', 'genre_top')])
    y_test = enc.transform(tracks.loc[test, ('track', 'genre_top')])

    X_train = features.loc[train, feature_set].to_numpy()
    X_val = features.loc[val, feature_set].to_numpy()
    X_test = features.loc[test, feature_set].to_numpy()
    X_train, y_train = shuffle(X_train, y_train, random_state=RANDOM_STATE)

    scaler = StandardScaler(copy=False)
    scaler.fit_transform(X_train)
    scaler.transform(X_val)
    scaler.transform(X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test, len(enc.classes_)


def load_multi(feature_set):
    tracks = utils.load(os.path.join(ROOT, 'data/fma_metadata/tracks.csv'))
    features = utils.load(os.path.join(ROOT, 'data/fma_metadata/features.csv'))
    subset = tracks.index[tracks['set', 'subset'] <= 'medium']
    tracks = tracks.loc[subset]
    features = features.loc[subset]

    train = tracks.index[tracks['set', 'split'] == 'training']
    val = tracks.index[tracks['set', 'split'] == 'validation']
    test = tracks.index[tracks['set', 'split'] == 'test']

    enc = MultiLabelBinarizer()
    y_train = enc.fit_transform(tracks.loc[train, ('track', 'genres_all')])
    y_val = enc.transform(tracks.loc[val, ('track', 'genres_all')])
    y_test = enc.transform(tracks.loc[test, ('track', 'genres_all')])

    X_train = features.loc[train, feature_set].to_numpy()
    X_val = features.loc[val, feature_set].to_numpy()
    X_test = features.loc[test, feature_set].to_numpy()
    X_train, y_train = shuffle(X_train, y_train, random_state=RANDOM_STATE)

    scaler = StandardScaler(copy=False)
    scaler.fit_transform(X_train)
    scaler.transform(X_val)
    scaler.transform(X_test)
    return (X_train, y_train, X_val, y_val, X_test, y_test,
            list(enc.classes_))


def mcnemar_exact(correct_a, correct_b):
    """Paired correctness comparison with McNemar exact and chi-square tests."""
    a = int(np.sum(correct_a & correct_b))
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    d = int(np.sum(~correct_a & ~correct_b))
    n = len(correct_a)

    if b + c == 0:
        exact_p = 1.0
        chi2_stat = 0.0
        chi2_p = 1.0
    else:
        exact_p = float(binomtest(b, b + c, p=0.5).pvalue)
        chi2_stat = (abs(b - c) - 1.0) ** 2 / (b + c)
        chi2_p = float(chi2.sf(chi2_stat, df=1))

    rng = np.random.default_rng(RANDOM_STATE)
    diffs = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        diffs[i] = correct_a[idx].mean() - correct_b[idx].mean()
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

    return {
        'n_test': n,
        'accuracy_a': float(correct_a.mean()),
        'accuracy_b': float(correct_b.mean()),
        'difference': float(correct_a.mean() - correct_b.mean()),
        'difference_ci95_low': float(ci_low),
        'difference_ci95_high': float(ci_high),
        'mcnemar_table': {
            'both_correct': a,
            'a_only_correct': b,
            'b_only_correct': c,
            'both_wrong': d,
        },
        'mcnemar_exact_p': exact_p,
        'mcnemar_chi2': float(chi2_stat),
        'mcnemar_chi2_p': chi2_p,
    }


def report(task, model_a, model_b, correct_a, correct_b):
    result = mcnemar_exact(correct_a, correct_b)
    result.update({'task': task, 'model_a': model_a, 'model_b': model_b})

    print('\n=== {} ==='.format(task), flush=True)
    print('A: {}  accuracy={:.2%}'.format(
        model_a, result['accuracy_a']), flush=True)
    print('B: {}  accuracy={:.2%}'.format(
        model_b, result['accuracy_b']), flush=True)
    print('difference (A-B): {:+.4f} percentage points, 95% CI '
          '[{:+.4f}, {:+.4f}]'.format(
              result['difference'] * 100,
              result['difference_ci95_low'] * 100,
              result['difference_ci95_high'] * 100), flush=True)
    t = result['mcnemar_table']
    print('McNemar table: both correct={both_correct}, '
          'A only={a_only_correct}, B only={b_only_correct}, '
          'both wrong={both_wrong}'.format(**t), flush=True)
    print('McNemar exact p={:.4f}; chi2 p={:.4f}'.format(
        result['mcnemar_exact_p'], result['mcnemar_chi2_p']), flush=True)
    print('Significant at 0.05: {}'.format(
        'YES' if result['mcnemar_exact_p'] < 0.05 else 'NO'), flush=True)
    return result


def tabpfn_single_test():
    """Compare TabPFN-3.5 with the previous best single-label model (SVCrbf).

    TabPFN-3.5 is evaluated on the 287-dim XGBoost-best feature set
    (mfcc/contrast/chroma/centroid/zcr), which is also its best feature set.
    SVCrbf keeps the original best 196-dim feature set.
    """
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as exc:
        print('TabPFN unavailable, skipping: {!r}'.format(exc), flush=True)
        return None

    print('Training single-label TabPFN-3.5...', flush=True)
    Xtr, ytr, Xva, yva, Xte, yte, _ = load_single(FEATURE_SET_SINGLE)

    tabpfn_kwargs = dict(
        device=os.environ.get('ML_TABPFN_DEVICE', 'auto'),
        random_state=RANDOM_STATE,
    )
    model_path = os.environ.get('ML_TABPFN_MODEL_PATH')
    if model_path:
        tabpfn_kwargs['model_path'] = model_path

    t = time.time()
    tabpfn = TabPFNClassifier(**tabpfn_kwargs)
    tabpfn.fit(Xtr, ytr)
    pred_tabpfn = tabpfn.predict(Xte)
    print('TabPFN-3.5 trained in {:.1f}s'.format(time.time() - t), flush=True)

    Xtr2, ytr2, Xva2, yva2, Xte2, yte2, _ = load_single(
        FEATURE_SET_SINGLE_BEST)
    t = time.time()
    svc = SVC(kernel='rbf').fit(Xtr2, ytr2)
    pred_svc = svc.predict(Xte2)
    print('SVCrbf baseline trained in {:.1f}s'.format(time.time() - t), flush=True)

    assert np.array_equal(yte, yte2)
    correct_tabpfn = pred_tabpfn == yte
    correct_svc = pred_svc == yte
    return report('Single-label: TabPFN-3.5 vs original best SVCrbf',
                  'TabPFN-3.5', 'SVCrbf', correct_tabpfn, correct_svc)


def tabpfn_multi_test():
    """Compare multi-label TabPFN-3.5 with the previous best model (MLP1).

    TabPFN-3.5 is evaluated on its best multi-label feature set (287 dims,
    mfcc/contrast/chroma/centroid/zcr); MLP1 is evaluated on its best
    multi-label feature set (322 dims, .../tonnetz).
    """
    print('\nTraining multi-label TabPFN-3.5...', flush=True)
    Xtr, ytr, Xva, yva, Xte, yte, classes = load_multi(FEATURE_SET_MULTI)

    tabpfn = my_TabPFN.build_multilabel_classifier()
    if tabpfn is None:
        print('TabPFN multi-label unavailable, skipping', flush=True)
        return None

    t = time.time()
    tabpfn.fit(Xtr, ytr)
    pred_tabpfn = tabpfn.predict(Xte)
    print('TabPFN-3.5 multi-label trained in {:.1f}s'.format(
        time.time() - t), flush=True)

    Xtr2, ytr2, Xva2, yva2, Xte2, yte2, classes2 = load_multi(
        FEATURE_SET_MULTI_BEST)
    t = time.time()
    mlp = MLPClassifier(
        hidden_layer_sizes=(100,), max_iter=1000, early_stopping=True,
        n_iter_no_change=10, random_state=RANDOM_STATE)
    mlp.fit(Xtr2, ytr2)
    pred_mlp = mlp.predict(Xte2)
    print('MLP1 baseline trained in {:.1f}s'.format(time.time() - t), flush=True)

    assert classes == classes2
    assert np.array_equal(yte, yte2)
    correct_tabpfn = (pred_tabpfn == yte).all(axis=1)
    correct_mlp = (pred_mlp == yte2).all(axis=1)
    return report('Multi-label: TabPFN-3.5 vs original best MLP1',
                  'TabPFN-3.5', 'MLP1', correct_tabpfn, correct_mlp)


def main():
    tabpfn_single = tabpfn_single_test()
    tabpfn_multi = tabpfn_multi_test()

    results = {'tabpfn_vs_best_single': tabpfn_single,
               'tabpfn_vs_best_multi': tabpfn_multi}
    out = os.path.join(ROOT, 'my_statistic_tests_results.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print('\nSaved', out, flush=True)


if __name__ == '__main__':
    main()