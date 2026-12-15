#!/usr/bin/env python3
"""FMA genre classification with alternative machine-learning models.

This mirrors the feature-based part of baselines.py (single-label and
multi-label classification) but replaces the sklearn baselines with gradient
boosting / tree models: XGBoost, LightGBM, CatBoost,
HistGradientBoosting and ExtraTrees, plus the tabular foundation model
TabPFN-3.5 (single-label by default; multi-label with ML_TABPFN_MULTI=1).
Deep learning is intentionally not included.
"""

import os

# Avoid nested BLAS/OpenMP parallelism: feature sets are already evaluated in
# parallel worker processes.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from sklearn.utils import shuffle
from sklearn.preprocessing import (LabelEncoder, MultiLabelBinarizer,
                                   StandardScaler)
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier

import xgboost as xgb
import lightgbm as lgb

try:
    from catboost import CatBoostClassifier
    HAVE_CATBOOST = True
except ImportError:
    CatBoostClassifier = None
    HAVE_CATBOOST = False

# TabPFN-specific configuration and the lazy classifier live in my_TabPFN.py.
import my_TabPFN

import utils

ROOT = '/disk_code/code/fma_modified'
os.chdir(ROOT)

PART_DIR = os.path.join(ROOT, 'my_ml_parts')
SCORES_SINGLE = os.path.join(ROOT, 'my_ml_scores_single.csv')
TIMES_SINGLE = os.path.join(ROOT, 'my_ml_times_single.csv')
SCORES_MULTI = os.path.join(ROOT, 'my_ml_scores_multi.csv')
TIMES_MULTI = os.path.join(ROOT, 'my_ml_times_multi.csv')

WORKERS = max(1, int(os.environ.get('ML_WORKERS', min(8, os.cpu_count() or 1))))
QUICK = os.environ.get('ML_QUICK', '').lower() in ('1', 'true', 'yes')
SECTION = os.environ.get('ML_SECTION', 'both').lower()
XGB_DEVICE = os.environ.get('ML_XGB_DEVICE', 'cpu')

# Global classifier dictionary inherited by forked workers.
ACTIVE_CLASSIFIERS = {}


def make_classifiers(multi_label=False):
    n_estimators = 60 if QUICK else (100 if multi_label else 300)
    max_depth = 4 if QUICK else 6

    xgb_kwargs = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method='hist',
        n_jobs=1,
        random_state=42,
        eval_metric='logloss' if multi_label else 'mlogloss',
        verbosity=0,
    )
    if XGB_DEVICE != 'cpu':
        xgb_kwargs['device'] = XGB_DEVICE

    # LightGBM needs stronger regularization than the other boosted trees on
    # these standardized features: with 31 leaves, no depth cap and
    # learning_rate=0.1 its multiclass training diverged on several feature
    # sets (e.g. mfcc), producing ~30% accuracy.  The shallower, lower-rate
    # configuration below is stable and competitive with XGBoost/CatBoost.
    lgb_kwargs = dict(
        n_estimators=60 if QUICK else 300,
        num_leaves=15,
        max_depth=5,
        learning_rate=0.05,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )

    classifiers = {
        'XGB': xgb.XGBClassifier(**xgb_kwargs),
        'LGBM': lgb.LGBMClassifier(**lgb_kwargs),
        'HGB': HistGradientBoostingClassifier(
            max_iter=n_estimators, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=True, n_iter_no_change=20, random_state=42),
        'ET': ExtraTreesClassifier(
            n_estimators=n_estimators, max_features='sqrt', n_jobs=1,
            random_state=42),
    }

    if HAVE_CATBOOST:
        classifiers['CatBoost'] = CatBoostClassifier(
            iterations=n_estimators, depth=max_depth, learning_rate=0.1,
            loss_function='MultiClass', verbose=False, random_seed=42,
            thread_count=1)

    if multi_label:
        # TabPFN provides its own memory-safe one-vs-rest estimator; the tree
        # models still use sklearn's OneVsRestClassifier.
        tabpfn_clf = my_TabPFN.build_multilabel_classifier()
    else:
        tabpfn_clf = my_TabPFN.build_classifier()
    if tabpfn_clf is not None:
        classifiers['TabPFN'] = tabpfn_clf

    if multi_label:
        # One-vs-rest is needed for the 151-genre indicator matrix. HGB is
        # omitted because 151 separate boosted models would dominate runtime.
        # TabPFN is only present when ML_TABPFN_MULTI=1 and already handles
        # the multi-label target itself.
        allowed = ('XGB', 'LGBM', 'ET', 'CatBoost', 'TabPFN')
        classifiers = {
            name: (clf if name == 'TabPFN'
                   else OneVsRestClassifier(clf, n_jobs=2))
            for name, clf in classifiers.items()
            if name in allowed
        }

    return classifiers


def load_data():
    tracks = utils.load(os.path.join(ROOT, 'data/fma_metadata/tracks.csv'))
    features = utils.load(os.path.join(ROOT, 'data/fma_metadata/features.csv'))
    echonest = utils.load(os.path.join(ROOT, 'data/fma_metadata/echonest.csv'))

    np.testing.assert_array_equal(features.index, tracks.index)
    assert echonest.index.isin(tracks.index).all()

    subset = tracks.index[tracks['set', 'subset'] <= 'medium']
    tracks = tracks.loc[subset]
    features = features.loc[subset]
    return tracks, features


def make_feature_sets(features):
    feature_sets = {name: name for name in features.columns.levels[0]}
    feature_sets.update({
        'mfcc/contrast': ['mfcc', 'spectral_contrast'],
        'mfcc/contrast/chroma': ['mfcc', 'spectral_contrast', 'chroma_cens'],
        'mfcc/contrast/centroid': ['mfcc', 'spectral_contrast',
                                   'spectral_centroid'],
        'mfcc/contrast/chroma/centroid': ['mfcc', 'spectral_contrast',
                                          'chroma_cens',
                                          'spectral_centroid'],
        'mfcc/contrast/chroma/centroid/tonnetz': [
            'mfcc', 'spectral_contrast', 'chroma_cens',
            'spectral_centroid', 'tonnetz'],
        'mfcc/contrast/chroma/centroid/zcr': [
            'mfcc', 'spectral_contrast', 'chroma_cens',
            'spectral_centroid', 'zcr'],
        'all_non-echonest': list(features.columns.levels[0]),
    })
    if QUICK:
        feature_sets = {'mfcc': feature_sets['mfcc']}
    return feature_sets


def pre_process(tracks, features, columns, train, val, test,
                multi_label=False):
    if not multi_label:
        enc = LabelEncoder()
        labels = tracks['track', 'genre_top']
    else:
        enc = MultiLabelBinarizer()
        labels = tracks['track', 'genres_all']

    y_train = enc.fit_transform(labels[train])
    y_val = enc.transform(labels[val])
    y_test = enc.transform(labels[test])

    X_train = features.loc[train, columns].to_numpy()
    X_val = features.loc[val, columns].to_numpy()
    X_test = features.loc[test, columns].to_numpy()

    X_train, y_train = shuffle(X_train, y_train, random_state=42)

    scaler = StandardScaler(copy=False)
    scaler.fit_transform(X_train)
    scaler.transform(X_val)
    scaler.transform(X_test)

    return y_train, y_val, y_test, X_train, X_val, X_test


def part_path(tag, fset_name):
    safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in fset_name)
    return os.path.join(PART_DIR, '{}__{}.csv'.format(tag, safe))


def evaluate_feature_set(task):
    fset_name, fset, multi_label, tag = task
    from threadpoolctl import threadpool_limits

    part = part_path(tag, fset_name)
    if os.path.exists(part):
        done = pd.read_csv(part, index_col=0)
    else:
        done = pd.DataFrame(columns=['dim', 'score', 'time'])

    y_train, y_val, y_test, X_train, X_val, X_test = pre_process(
        tracks, features_all, fset, train, val, test, multi_label)
    dim = X_train.shape[1]

    rows = {}
    for clf_name, clf in ACTIVE_CLASSIFIERS.items():
        if clf_name in done.index and pd.notna(done.loc[clf_name, 'score']):
            r = done.loc[clf_name]
            rows[clf_name] = {
                'dim': int(r['dim']),
                'score': float(r['score']),
                'time': float(r['time']),
            }
            print('  {} | {} ({} features, cached)'.format(
                fset_name, clf_name, dim), flush=True)
            continue

        print('  {} | {} ({} features)'.format(fset_name, clf_name, dim),
              flush=True)
        t = time.process_time()
        try:
            with threadpool_limits(limits=1):
                clf.fit(X_train, y_train)
                score = clf.score(X_test, y_test)
            elapsed = time.process_time() - t
            rows[clf_name] = {'dim': dim, 'score': score, 'time': elapsed}
            print('    score={:.2%} time={:.1f}s'.format(score, elapsed),
                  flush=True)
        except Exception as exc:
            elapsed = time.process_time() - t
            rows[clf_name] = {'dim': dim, 'score': np.nan, 'time': elapsed,
                              'error': repr(exc)}
            print('    FAILED: {!r}'.format(exc), flush=True)

        pd.DataFrame.from_dict(rows, orient='index').to_csv(part)

    return fset_name, pd.DataFrame.from_dict(rows, orient='index')


def test_models_features(classifiers, feature_sets, multi_label=False,
                         tag='single'):
    global ACTIVE_CLASSIFIERS
    ACTIVE_CLASSIFIERS = classifiers

    os.makedirs(PART_DIR, exist_ok=True)
    tasks = [(name, fset, multi_label, tag) for name, fset in feature_sets.items()]
    results = {}
    failures = {}

    n_workers = min(WORKERS, len(tasks)) or 1
    if 'TabPFN' in classifiers and n_workers > my_TabPFN.WORKERS:
        # Several GPU-bound TabPFN workers would contend for the same device.
        n_workers = min(n_workers, my_TabPFN.WORKERS)
    print('Evaluating {} feature sets with {} workers.'.format(
        len(tasks), n_workers), flush=True)

    ctx = multiprocessing.get_context('fork')
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futures = {ex.submit(evaluate_feature_set, task): task[0]
                   for task in tasks}
        for future in as_completed(futures):
            name = futures[future]
            try:
                name, df = future.result()
                results[name] = df
                print('finished {}'.format(name), flush=True)
            except Exception as exc:
                failures[name] = repr(exc)
                print('FAILED {}: {!r}'.format(name, exc), flush=True)

    columns = ['dim'] + list(classifiers.keys())
    scores = pd.DataFrame(index=list(feature_sets.keys()), columns=columns,
                          dtype=object)
    times = pd.DataFrame(index=list(feature_sets.keys()),
                         columns=list(classifiers.keys()), dtype=object)

    for name, df in results.items():
        for clf_name in classifiers:
            if clf_name in df.index:
                row = df.loc[clf_name]
                scores.loc[name, 'dim'] = int(row['dim'])
                scores.loc[name, clf_name] = (np.nan if pd.isna(row['score'])
                                              else float(row['score']))
                times.loc[name, clf_name] = float(row['time'])

    scores_file = SCORES_MULTI if multi_label else SCORES_SINGLE
    times_file = TIMES_MULTI if multi_label else TIMES_SINGLE
    scores.to_csv(scores_file)
    times.to_csv(times_file)

    if failures:
        print('Feature sets that failed: {}'.format(failures), flush=True)
        raise RuntimeError('{} feature set(s) failed'.format(len(failures)))

    return scores, times


def print_summary(scores, label):
    clfs = [c for c in scores.columns if c != 'dim']
    print('\n=== {} ==='.format(label), flush=True)
    for fset, row in scores.iterrows():
        vals = pd.to_numeric(row[clfs], errors='coerce')
        if vals.notna().any():
            best = vals.idxmax()
            print('{:45s} {:8s} {:.2%}'.format(fset, best, vals[best]),
                  flush=True)
    overall = pd.to_numeric(scores[clfs].stack(), errors='coerce').idxmax()
    print('Overall best: {} on {}'.format(overall[1], overall[0]), flush=True)


def main():
    global tracks, features_all, train, val, test

    tracks, features_all = load_data()
    train = tracks.index[tracks['set', 'split'] == 'training']
    val = tracks.index[tracks['set', 'split'] == 'validation']
    test = tracks.index[tracks['set', 'split'] == 'test']

    print('{} training, {} validation, {} testing'.format(
        len(train), len(val), len(test)), flush=True)
    model_names = ['XGB', 'LGBM', 'HGB', 'ET']
    if HAVE_CATBOOST:
        model_names.append('CatBoost')
    if my_TabPFN.HAVE_TABPFN:
        model_names.append('TabPFN')
    print('Models: {}'.format(', '.join(model_names)), flush=True)
    if my_TabPFN.HAVE_TABPFN:
        print('TabPFN: {}'.format(my_TabPFN.describe()), flush=True)

    feature_sets = make_feature_sets(features_all)

    if SECTION in ('both', 'single'):
        classifiers = make_classifiers(multi_label=False)
        scores, times = test_models_features(
            classifiers, feature_sets, multi_label=False, tag='single')
        print_summary(scores, 'single-label results')

    if SECTION in ('both', 'multi'):
        multi_feature_sets = {
            'mfcc': 'mfcc',
            'mfcc/contrast/chroma/centroid/tonnetz': [
                'mfcc', 'spectral_contrast', 'chroma_cens',
                'spectral_centroid', 'tonnetz'],
            'mfcc/contrast/chroma/centroid/zcr': [
                'mfcc', 'spectral_contrast', 'chroma_cens',
                'spectral_centroid', 'zcr'],
        }
        if QUICK:
            multi_feature_sets = {'mfcc': 'mfcc'}
        classifiers = make_classifiers(multi_label=True)
        scores, times = test_models_features(
            classifiers, multi_feature_sets, multi_label=True, tag='multi')
        print_summary(scores, 'multi-label results')


if __name__ == '__main__':
    main()