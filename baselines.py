#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Converted from baselines.ipynb (Jupyter notebook) to a Python script.
# Markdown cells are preserved as comments.

# %% [markdown]
# # [FMA: A Dataset For Music Analysis](https://github.com/mdeff/fma)
#
# Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst, Xavier Bresson, EPFL LTS2.
#
# ## Baselines
#
# * This notebook evaluates standard classifiers from scikit-learn on the provided features.
# * Moreover, it evaluates Deep Learning models on both audio and spectrograms.

# %%
import time
import os
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import IPython.display as ipd
from tqdm import tqdm
import numpy as np
import pandas as pd

from sklearn.utils import shuffle
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder, LabelBinarizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
#from sklearn.gaussian_process import GaussianProcessClassifier
#from sklearn.gaussian_process.kernels import RBF
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.multiclass import OneVsRestClassifier

import utils

# Number of feature sets evaluated in parallel. Each worker uses a single BLAS
# thread, which is faster than many threads on this small CPU workload.
MAX_WORKERS = max(1, int(os.environ.get('FMA_WORKERS', min(8, os.cpu_count() or 1))))
PART_DIR = 'baselines_parts'

# %%
AUDIO_DIR = os.environ.get('AUDIO_DIR')

tracks = utils.load('data/fma_metadata/tracks.csv')
features = utils.load('data/fma_metadata/features.csv')
echonest = utils.load('data/fma_metadata/echonest.csv')

np.testing.assert_array_equal(features.index, tracks.index)
assert echonest.index.isin(tracks.index).all()

tracks.shape, features.shape, echonest.shape

# %% [markdown]
# ## Subset

# %%
subset = tracks.index[tracks['set', 'subset'] <= 'medium']

assert subset.isin(tracks.index).all()
assert subset.isin(features.index).all()

features_all = features.join(echonest, how='inner').sort_index(axis=1)
print('Not enough Echonest features: {}'.format(features_all.shape))

tracks = tracks.loc[subset]
features_all = features.loc[subset]

tracks.shape, features_all.shape

# %%
train = tracks.index[tracks['set', 'split'] == 'training']
val = tracks.index[tracks['set', 'split'] == 'validation']
test = tracks.index[tracks['set', 'split'] == 'test']

print('{} training examples, {} validation examples, {} testing examples'.format(*map(len, [train, val, test])))

genres = list(LabelEncoder().fit(tracks['track', 'genre_top']).classes_)
#genres = list(tracks['track', 'genre_top'].unique())
print('Top genres ({}): {}'.format(len(genres), genres))
genres = list(MultiLabelBinarizer().fit(tracks['track', 'genres_all']).classes_)
print('All genres ({}): {}'.format(len(genres), genres))

# %% [markdown]
# ## 1 Multiple classifiers and feature sets
#
# Todo:
# * Cross-validation for hyper-parameters.
# * Dimensionality reduction?

# %% [markdown]
# ### 1.1 Pre-processing

# %%
def pre_process(tracks, features, columns, multi_label=False, verbose=False):
    if not multi_label:
        # Assign an integer value to each genre.
        enc = LabelEncoder()
        labels = tracks['track', 'genre_top']
        #y = enc.fit_transform(tracks['track', 'genre_top'])
    else:
        # Create an indicator matrix.
        enc = MultiLabelBinarizer()
        labels = tracks['track', 'genres_all']
        #labels = tracks['track', 'genres']

    # Split in training, validation and testing sets.
    y_train = enc.fit_transform(labels[train])
    y_val = enc.transform(labels[val])
    y_test = enc.transform(labels[test])
    X_train = features.loc[train, columns].to_numpy()
    X_val = features.loc[val, columns].to_numpy()
    X_test = features.loc[test, columns].to_numpy()
    
    X_train, y_train = shuffle(X_train, y_train, random_state=42)
    
    # Standardize features by removing the mean and scaling to unit variance.
    scaler = StandardScaler(copy=False)
    scaler.fit_transform(X_train)
    scaler.transform(X_val)
    scaler.transform(X_test)
    
    return y_train, y_val, y_test, X_train, X_val, X_test

# %% [markdown]
# ### 1.2 Single genre

# %%
def _part_path(tag, fset_name):
    safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in fset_name)
    return os.path.join(PART_DIR, '{}__{}.csv'.format(tag, safe))


def _evaluate_feature_set(task):
    """Evaluate all classifiers on one feature set (runs in a worker process)."""
    fset_name, fset, multi_label, tag = task
    from threadpoolctl import threadpool_limits

    part = _part_path(tag, fset_name)
    if os.path.exists(part):
        done = pd.read_csv(part, index_col=0)
    else:
        done = pd.DataFrame(columns=['dim', 'score', 'time'])

    y_train, y_val, y_test, X_train, X_val, X_test = pre_process(
        tracks, features_all, fset, multi_label)
    dim = X_train.shape[1]

    rows = {}
    for clf_name, clf in classifiers.items():
        if clf_name in done.index and pd.notna(done.loc[clf_name, 'score']):
            r = done.loc[clf_name]
            rows[clf_name] = {'dim': int(r['dim']), 'score': float(r['score']),
                              'time': float(r['time'])}
            print('  {} | {} ({} features, cached)'.format(
                fset_name, clf_name, dim), flush=True)
            continue

        print('  {} | {} ({} features)'.format(fset_name, clf_name, dim),
              flush=True)
        t = time.process_time()
        with threadpool_limits(limits=1):
            clf.fit(X_train, y_train)
            score = clf.score(X_test, y_test)
        elapsed = time.process_time() - t
        rows[clf_name] = {'dim': dim, 'score': score, 'time': elapsed}
        pd.DataFrame.from_dict(rows, orient='index').to_csv(part)
        print('    score={:.2%} time={:.1f}s'.format(score, elapsed), flush=True)

    return fset_name, pd.DataFrame.from_dict(rows, orient='index')


def test_classifiers_features(classifiers, feature_sets, multi_label=False, tag='single'):
    os.makedirs(PART_DIR, exist_ok=True)
    tasks = [(name, fset, multi_label, tag) for name, fset in feature_sets.items()]
    results = {}
    failures = {}

    n_workers = min(MAX_WORKERS, len(tasks)) or 1
    print('Evaluating {} feature sets with {} workers.'.format(
        len(tasks), n_workers), flush=True)

    ctx = multiprocessing.get_context('fork')
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futures = {ex.submit(_evaluate_feature_set, task): task[0]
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
                scores.loc[name, 'dim'] = int(df.loc[clf_name, 'dim'])
                scores.loc[name, clf_name] = float(df.loc[clf_name, 'score'])
                times.loc[name, clf_name] = float(df.loc[clf_name, 'time'])
    scores.to_csv('baselines_scores_{}.csv'.format(tag))
    times.to_csv('baselines_times_{}.csv'.format(tag))

    if failures:
        print('Feature sets that failed: {}'.format(failures), flush=True)
        raise RuntimeError('{} feature set(s) failed'.format(len(failures)))

    return scores, times

def format_scores(scores):
    def highlight(s):
        is_max = s == max(s[1:])
        return ['background-color: yellow' if v else '' for v in is_max]
    scores = scores.style.apply(highlight, axis=1)
    return scores.format('{:.2%}', subset=pd.IndexSlice[:, scores.columns[1]:])

# %%
classifiers = {
    'LR': LogisticRegression(),
    'kNN': KNeighborsClassifier(n_neighbors=200, n_jobs=-1),
    'SVCrbf': SVC(kernel='rbf'),
    'SVCpoly1': SVC(kernel='poly', degree=1),
    'linSVC1': SVC(kernel="linear"),
    'linSVC2': LinearSVC(),
    #GaussianProcessClassifier(1.0 * RBF(1.0), warm_start=True),
    'DT': DecisionTreeClassifier(max_depth=5),
    'RF': RandomForestClassifier(max_depth=5, n_estimators=10, max_features=1, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(n_estimators=10),
    'MLP1': MLPClassifier(hidden_layer_sizes=(100,), max_iter=2000),
    'MLP2': MLPClassifier(hidden_layer_sizes=(200, 50), max_iter=2000),
    'NB': GaussianNB(),
    # QDA needs each class to have more samples than features for the default
    # SVD solver. Shrinkage makes it work on the smaller feature sets too.
    'QDA': QuadraticDiscriminantAnalysis(solver='eigen', shrinkage=0.1),
}

feature_sets = {
#    'echonest_audio': ('echonest', 'audio_features'),
#    'echonest_social': ('echonest', 'social_features'),
#    'echonest_temporal': ('echonest', 'temporal_features'),
#    'echonest_audio/social': ('echonest', ('audio_features', 'social_features')),
#    'echonest_all': ('echonest', ('audio_features', 'social_features', 'temporal_features')),
}
for name in features.columns.levels[0]:
    feature_sets[name] = name
feature_sets.update({
    'mfcc/contrast': ['mfcc', 'spectral_contrast'],
    'mfcc/contrast/chroma': ['mfcc', 'spectral_contrast', 'chroma_cens'],
    'mfcc/contrast/centroid': ['mfcc', 'spectral_contrast', 'spectral_centroid'],
    'mfcc/contrast/chroma/centroid': ['mfcc', 'spectral_contrast', 'chroma_cens', 'spectral_centroid'],
    'mfcc/contrast/chroma/centroid/tonnetz': ['mfcc', 'spectral_contrast', 'chroma_cens', 'spectral_centroid', 'tonnetz'],
    'mfcc/contrast/chroma/centroid/zcr': ['mfcc', 'spectral_contrast', 'chroma_cens', 'spectral_centroid', 'zcr'],
    'all_non-echonest': list(features.columns.levels[0])
})

scores, times = test_classifiers_features(classifiers, feature_sets)

ipd.display(format_scores(scores))
ipd.display(times.style.format('{:.4f}'))

# %% [markdown]
# ### 1.3 Multiple genres
#
# Todo:
# * Ignore rare genres? Count them higher up in the genre tree? On the other hand it's not much tracks.

# %%
classifiers = {
    #LogisticRegression(),
    'LR': OneVsRestClassifier(LogisticRegression()),
    'SVC': OneVsRestClassifier(SVC()),
    'MLP': MLPClassifier(max_iter=700),
}

feature_sets = {
#    'echonest_audio': ('echonest', 'audio_features'),
#    'echonest_temporal': ('echonest', 'temporal_features'),
    'mfcc': 'mfcc',
    'mfcc/contrast/chroma/centroid/tonnetz': ['mfcc', 'spectral_contrast', 'chroma_cens', 'spectral_centroid', 'tonnetz'],
    'mfcc/contrast/chroma/centroid/zcr': ['mfcc', 'spectral_contrast', 'chroma_cens', 'spectral_centroid', 'zcr'],
}

scores, times = test_classifiers_features(
    classifiers, feature_sets, multi_label=True, tag='multi')

ipd.display(format_scores(scores))
ipd.display(times.style.format('{:.4f}'))

# The deep learning sections below need the audio files, which are distributed
# separately from the metadata and features (fma_small.zip, fma_medium.zip, ...).
if not AUDIO_DIR or not os.path.isdir(AUDIO_DIR):
    print('AUDIO_DIR is not set or is not a directory; '
          'skipping the deep learning sections.')
    print('Set AUDIO_DIR (e.g. in .env) to the decompressed audio directory '
          'to run them.')
    sys.exit(0)

# %% [markdown]
# ## 2 Deep learning on raw audio
#
# Other architectures:
# * [Learning Features of Music from Scratch (MusicNet)](https://arxiv.org/abs/1611.09827), John Thickstun, Zaid Harchaoui, Sham Kakade.

# %%
import keras
from keras.layers import Activation, Dense, Conv1D, Conv2D, MaxPooling1D, Flatten, Reshape

labels_onehot = LabelBinarizer().fit_transform(tracks['track', 'genre_top'])
labels_onehot = pd.DataFrame(labels_onehot, index=tracks.index)

# %% [markdown]
# Load audio samples in parallel using `multiprocessing` so as to maximize CPU usage when decoding MP3s and making some optional pre-processing. There are multiple ways to load a waveform from a compressed MP3:
# * librosa uses audioread in the backend which can use many native libraries, e.g. ffmpeg
#     * resampling is very slow --> use `kaiser_fast`
#     * does not work with multi-processing, for keras `fit_generator()`
# * pydub is a high-level interface for audio modification, uses ffmpeg to load
#     * store a temporary `.wav`
# * directly pipe ffmpeg output
#     * fastest method
# * [pyAV](https://github.com/mikeboers/PyAV) may be a fastest alternative by linking to ffmpeg libraries

# %%
# Just be sure that everything is fine. Multiprocessing is tricky to debug.
utils.FfmpegLoader().load(utils.get_audio_path(AUDIO_DIR, 2))
SampleLoader = utils.build_sample_loader(AUDIO_DIR, labels_onehot, utils.FfmpegLoader())
SampleLoader(train, batch_size=2).__next__()[0].shape

# %%
# Keras 3 removed the old generator multiprocessing options. The sample
# loaders are infinite iterators, so wrap them in a generator function.
def sample_generator(loader):
    while True:
        yield next(loader)

NB_WORKER = len(os.sched_getaffinity(0))  # number of usables CPUs
params = {}

# %% [markdown]
# ### 2.1 Fully connected neural network
#
# * Two layers with 10 hiddens is no better than random, ~11%.
#
# Optimize data loading to be CPU / GPU bound, not IO bound. Larger batches means reduced training time, so increase batch time until memory exhaustion. Number of workers and queue size have no influence on speed.

# %%
loader = utils.FfmpegLoader(sampling_rate=2000)
SampleLoader = utils.build_sample_loader(AUDIO_DIR, labels_onehot, loader)
print('Dimensionality: {}'.format(loader.shape))

keras.backend.clear_session()

model = keras.models.Sequential()
model.add(Dense(1000, input_shape=loader.shape))
model.add(Activation("relu"))
model.add(Dense(100))
model.add(Activation("relu"))
model.add(Dense(labels_onehot.shape[1]))
model.add(Activation("softmax"))

optimizer = keras.optimizers.SGD(learning_rate=0.1, momentum=0.9, nesterov=True)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(sample_generator(SampleLoader(train, batch_size=64)), steps_per_epoch=max(1, train.size // 64), epochs=2, **params)
loss = model.evaluate(sample_generator(SampleLoader(val, batch_size=64)), steps=max(1, val.size // 64), **params)
loss = model.evaluate(sample_generator(SampleLoader(test, batch_size=64)), steps=max(1, test.size // 64), **params)
#Y = model.predict(sample_generator(SampleLoader(test, batch_size=64)), steps=max(1, test.size // 64), **params);

loss

# %% [markdown]
# ### 2.2 Convolutional neural network
#
# * Architecture: [End-to-end learning for music audio](http://www.mirlab.org/conference_papers/International_Conference/ICASSP%202014/papers/p7014-dieleman.pdf), Sander Dieleman, Benjamin Schrauwen.
# * Missing: track segmentation and class averaging (majority voting)
# * Compared with log-scaled mel-spectrograms instead of strided convolution as first layer.
# * Larger net: http://benanne.github.io/2014/08/05/spotify-cnns.html

# %%
loader = utils.FfmpegLoader(sampling_rate=16000)
#loader = utils.LibrosaLoader(sampling_rate=16000)
SampleLoader = utils.build_sample_loader(AUDIO_DIR, labels_onehot, loader)

keras.backend.clear_session()

model = keras.models.Sequential()
model.add(Reshape((-1, 1), input_shape=loader.shape))
print(model.output_shape)

model.add(Conv1D(128, 512, strides=512))
print(model.output_shape)
model.add(Activation("relu"))

model.add(Conv1D(32, 8))
print(model.output_shape)
model.add(Activation("relu"))
model.add(MaxPooling1D(4))

model.add(Conv1D(32, 8))
print(model.output_shape)
model.add(Activation("relu"))
model.add(MaxPooling1D(4))

print(model.output_shape)
#model.add(Dropout(0.25))
model.add(Flatten())
print(model.output_shape)
model.add(Dense(100))
model.add(Activation("relu"))
print(model.output_shape)
model.add(Dense(labels_onehot.shape[1]))
model.add(Activation("softmax"))
print(model.output_shape)

optimizer = keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
#optimizer = keras.optimizers.Adam()#lr=1e-5)#, momentum=0.9, nesterov=True)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(sample_generator(SampleLoader(train, batch_size=10)), steps_per_epoch=max(1, train.size // 10), epochs=20, **params)
loss = model.evaluate(sample_generator(SampleLoader(val, batch_size=10)), steps=max(1, val.size // 10), **params)
loss = model.evaluate(sample_generator(SampleLoader(test, batch_size=10)), steps=max(1, test.size // 10), **params)

loss

# %% [markdown]
# ### 2.3 Recurrent neural network

# %% [markdown]
# ## 3 Deep learning on extracted audio features
#
# Look at:
# * Pre-processing in Keras: https://github.com/keunwoochoi/kapre
# * Convolutional Recurrent Neural Networks for Music Classification: https://github.com/keunwoochoi/icassp_2017
# * Music Auto-Tagger: https://github.com/keunwoochoi/music-auto_tagging-keras
# * Pre-processor: https://github.com/bmcfee/pumpp

# %% [markdown]
# ### 3.1 ConvNet on MFCC
#
# * Architecture: [Automatic Musical Pattern Feature Extraction Using Convolutional Neural Network](http://www.iaeng.org/publication/IMECS2010/IMECS2010_pp546-550.pdf), Tom LH. Li, Antoni B. Chan and Andy HW. Chun
# * Missing: track segmentation and majority voting.
# * Best seen: 17.6%

# %%
class MfccLoader(utils.Loader):
    raw_loader = utils.FfmpegLoader(sampling_rate=22050)
    #shape = (13, 190)  # For segmented tracks.
    shape = (13, 2582)
    def load(self, filename):
        import librosa
        x = self.raw_loader.load(filename)
        # Each MFCC frame spans 23ms on the audio signal with 50% overlap with the adjacent frames.
        mfcc = librosa.feature.mfcc(y=x, sr=22050, n_mfcc=13, n_fft=512, hop_length=256)
        return mfcc

loader = MfccLoader()
SampleLoader = utils.build_sample_loader(AUDIO_DIR, labels_onehot, loader)
loader.load(utils.get_audio_path(AUDIO_DIR, 2))[0].shape

# %%
keras.backend.clear_session()

model = keras.models.Sequential()
model.add(Reshape((*loader.shape, 1),  input_shape=loader.shape))
print(model.output_shape)

model.add(Conv2D(3, (13, 10), strides=(1, 4)))
model.add(Activation("relu"))
print(model.output_shape)

model.add(Conv2D(15, (1, 10), strides=(1, 4)))
model.add(Activation("relu"))
print(model.output_shape)

model.add(Conv2D(65, (1, 10), strides=(1, 4)))
model.add(Activation("relu"))
print(model.output_shape)

model.add(Flatten())
print(model.output_shape)
model.add(Dense(labels_onehot.shape[1]))
model.add(Activation("softmax"))
print(model.output_shape)

optimizer = keras.optimizers.SGD(learning_rate=1e-3)
#optimizer = keras.optimizers.Adam()#lr=1e-5)#
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(sample_generator(SampleLoader(train, batch_size=16)), steps_per_epoch=max(1, train.size // 16), epochs=20, **params)
loss = model.evaluate(sample_generator(SampleLoader(val, batch_size=16)), steps=max(1, val.size // 16), **params)
loss = model.evaluate(sample_generator(SampleLoader(test, batch_size=16)), steps=max(1, test.size // 16), **params)
#Y = model.predict(sample_generator(SampleLoader(test, batch_size=16)), steps=max(1, test.size // 16), **params)

loss
