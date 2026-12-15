#!/usr/bin/env python3
"""TabPFN-3.5 integration for the FMA experiments.

This module owns the TabPFN-specific configuration, the lazy single-label
classifier wrapper and the multi-label one-vs-rest wrapper.
``my_machine_learning.py`` imports it; the wrappers import the ``tabpfn``
package only when they are first used inside a forked worker, so
PyTorch/CUDA is never initialised in the parent process.

Environment variables
---------------------
ML_TABPFN_DEVICE      torch device passed to TabPFNClassifier (default: auto)
ML_TABPFN_SUBSAMPLE   training rows per estimator; 0/none disables (default: 10000)
ML_TABPFN_ESTIMATORS  TabPFN forward passes per prediction, "auto" or an integer (default: auto)
ML_TABPFN_MODEL_PATH  optional local .safetensors checkpoint
ML_TABPFN_MULTI       1/true to enable TabPFN in the 151-label task
ML_TABPFN_WORKERS     max parallel workers when TabPFN is active (default: 1)
"""

import importlib.util
import os

import numpy as np

HAVE_TABPFN = importlib.util.find_spec('tabpfn') is not None

DEVICE = os.environ.get('ML_TABPFN_DEVICE', 'auto')

_SUBSAMPLE_RAW = os.environ.get('ML_TABPFN_SUBSAMPLE', '10000').strip()
if _SUBSAMPLE_RAW.lower() in ('', 'none', 'off', '0'):
    SUBSAMPLE = None
else:
    SUBSAMPLE = int(_SUBSAMPLE_RAW)

ESTIMATORS = os.environ.get('ML_TABPFN_ESTIMATORS', 'auto').strip()

# Optional path to a local TabPFN-3.5 safetensors checkpoint.  Without it the
# package looks in its own cache (~/.cache/tabpfn) and only then tries to
# download the gated weights from HuggingFace.
MODEL_PATH = os.environ.get('ML_TABPFN_MODEL_PATH', '').strip()

# One 151-label One-vs-Rest problem fits 151 TabPFN models, which is very
# expensive; enable it explicitly with ML_TABPFN_MULTI=1.
MULTI_LABEL = os.environ.get('ML_TABPFN_MULTI', '').lower() in (
    '1', 'true', 'yes')

# Each TabPFN worker wants its own GPU context, so keep parallelism low.
WORKERS = max(1, int(os.environ.get('ML_TABPFN_WORKERS', '1')))


def _tabpfn_kwargs():
    """Keyword arguments shared by the single- and multi-label wrappers."""
    kwargs = dict(
        device=DEVICE,
        n_estimators=(ESTIMATORS if ESTIMATORS == 'auto' else int(ESTIMATORS)),
        random_state=42,
    )
    if SUBSAMPLE is not None:
        kwargs['inference_config'] = {'SUBSAMPLE_SAMPLES': SUBSAMPLE}
    if MODEL_PATH:
        kwargs['model_path'] = MODEL_PATH
    return kwargs


class _LazyTabPFN:
    """Create the TabPFN classifier on first use inside a worker process.

    The parent process only builds the classifier dictionary, which is then
    inherited by ``fork``.  Deferring the import/instantiation avoids touching
    CUDA before the fork.
    """

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._model = None

    def _get(self):
        if self._model is None:
            from tabpfn import TabPFNClassifier
            self._model = TabPFNClassifier(**self._kwargs)
        return self._model

    def fit(self, X, y):
        self._get().fit(X, y)
        return self

    def score(self, X, y):
        return self._get().score(X, y)


class TabPFNMultiLabelClassifier:
    """One-vs-rest TabPFN-3.5 classifier for multi-label indicator targets.

    TabPFN has no native multi-label head.  A plain ``OneVsRestClassifier``
    would retain 151 fitted TabPFN estimators at once, which is prohibitive
    in GPU memory.  This wrapper instead keeps the training matrix and, for
    each label, fits and predicts with a single reused TabPFN instance.  The
    resulting predictions match one-vs-rest with a 0.5 probability threshold;
    ``score`` is exact-match (subset) accuracy, as used for the FMA
    multi-label task.
    """

    def __init__(self, **kwargs):
        self._kwargs = kwargs if kwargs else _tabpfn_kwargs()
        self.n_labels_ = None
        self._X_train = None
        self._y_train = None

    def _make_base(self):
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(**self._kwargs)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if y.ndim != 2:
            raise ValueError(
                'TabPFNMultiLabelClassifier expects a 2-D indicator matrix, '
                'got shape {}'.format(y.shape))
        self._X_train = X
        self._y_train = y.astype(np.int8, copy=False)
        self.n_labels_ = y.shape[1]
        self.classes_ = np.arange(self.n_labels_)
        return self

    def predict(self, X):
        if self._X_train is None:
            raise RuntimeError('TabPFNMultiLabelClassifier is not fitted')
        X = np.asarray(X)
        predictions = np.zeros((X.shape[0], self.n_labels_), dtype=bool)
        clf = self._make_base()
        print('    TabPFN multi-label: fitting {} labels'.format(
            self.n_labels_), flush=True)
        for label in range(self.n_labels_):
            y_label = self._y_train[:, label]
            values = np.unique(y_label)
            if len(values) < 2:
                # Constant label: no model can be fitted on a single class.
                predictions[:, label] = bool(values[0]) if len(values) else False
                continue
            clf.fit(self._X_train, y_label)
            predictions[:, label] = clf.predict(X).astype(bool)
            if (label + 1) % 25 == 0:
                print('    TabPFN multi-label: {}/{} labels'.format(
                    label + 1, self.n_labels_), flush=True)
        return predictions

    def score(self, X, y):
        y = np.asarray(y).astype(bool)
        predictions = self.predict(X)
        return float(np.mean(np.all(predictions == y, axis=1)))


def build_classifier():
    """Return a lazy TabPFN-3.5 classifier, or None if tabpfn is unavailable."""
    if not HAVE_TABPFN:
        return None
    return _LazyTabPFN(**_tabpfn_kwargs())


def build_multilabel_classifier():
    """Return a multi-label TabPFN-3.5 estimator.

    Returns None when tabpfn is unavailable or ML_TABPFN_MULTI is not set.
    """
    if not HAVE_TABPFN or not MULTI_LABEL:
        return None
    return TabPFNMultiLabelClassifier(**_tabpfn_kwargs())


def describe():
    """Human-readable configuration summary for the run log."""
    return 'device={} subsample={} n_estimators={} multi_label={}'.format(
        DEVICE, SUBSAMPLE, ESTIMATORS, MULTI_LABEL)