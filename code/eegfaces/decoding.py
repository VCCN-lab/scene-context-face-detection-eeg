"""
Time-resolved decoding of on-screen face side (left vs right).

For one participant and condition, at every time point:

* Broadband (Fig. 3b): the features are the voltages of all channels at the
  10 samples (50 ms) of a sliding window, advanced in 5 ms steps.
* Frequency bands (Fig. 3c-f): the features are the single-trial Morlet power
  of all channels at one sample, averaged over the band's frequencies.

Both decode single trials with stratified 10-fold cross-validation, but with
different classifiers:

* Broadband: within each training fold the features are standardised, reduced
  by PCA to the components explaining 99% of the variance and a linear SVM is
  trained (cfg.SVM_C). The score is the balanced accuracy on the test fold (the
  mean of the two classes' accuracies; it equals the area under the ROC curve
  of the predicted labels), averaged over folds.
* Frequency bands: the power at each sample is
  standardised across trials, an SVM with a radial-basis-function kernel
  (scikit-learn's default SVC) is trained, and the score is the area under the
  ROC curve of its decision values on the test fold, averaged over folds. The
  folds are not shuffled (consecutive trials of each side form a fold), so the
  band results are deterministic.

The induced-only control (Supplemental Note 4) removes the phase-locked
(evoked) response from every trial before the Morlet transform: from each
trial it subtracts the average of all OTHER trials of the same side and
condition (a leave-one-out ERP, so a trial never contributes to the response
removed from it). What remains is non-phase-locked activity; its band power is
decoded exactly like the main band analysis. Under the null hypothesis the
residuals carry no side information, so using the label to pick the ERP
cannot create decodability.
"""

import warnings

import numpy as np
from mne.time_frequency import tfr_array_morlet
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC, LinearSVC

from . import config as cfg


def classifier(pca=False, seed=0):
    """Standardisation, optional PCA (cfg.PCA_VARIANCE) and a linear SVM."""
    steps = [StandardScaler()]
    if pca:
        steps.append(PCA(n_components=cfg.PCA_VARIANCE, svd_solver="full"))
    steps.append(LinearSVC(C=cfg.SVM_C, max_iter=cfg.SVM_MAX_ITER,
                           random_state=seed))
    return make_pipeline(*steps)


def band_classifier():
    """The band-power classifier: scikit-learn's default SVC (RBF kernel,
    C = 1, gamma = "scale")."""
    return SVC()


def band_auc(features, y, folds):
    """AUC per sample of the band classifier, averaged over folds.

    `features` is (n_times, n_samples, n_features). The features of every
    sample are standardised across all trials first (an unsupervised step that
    does not use the labels)."""
    auc = np.zeros(len(features))
    for t, x in enumerate(features):
        x = StandardScaler().fit_transform(x)
        for train, test in folds:
            clf = band_classifier().fit(x[train], y[train])
            auc[t] += roc_auc_score(y[test], clf.decision_function(x[test]))
    return auc / len(folds)


def balanced_accuracy(y, pred):
    """Mean of the per-class accuracies."""
    return np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)])


def windows(x, n=cfg.WINDOW):
    """(n_trials, n_channels, n_times) -> (n_windows, n_trials, n_features).

    Window w holds samples w ... w + n - 1 of every channel; it is labelled by
    the time of its centre (cfg.BROADBAND_TIMES)."""
    v = np.lib.stride_tricks.sliding_window_view(x, n, axis=2)
    n_tr, n_ch, n_win, n_s = v.shape
    return v.transpose(2, 0, 1, 3).reshape(n_win, n_tr, n_ch * n_s)


def cross_validate(features, y, folds, pca, seed):
    """Balanced accuracy per time point, averaged over folds.

    `features` is (n_times, n_samples, n_features); `folds` a list of
    (train, test) index arrays."""
    acc = np.zeros(len(features))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for t, x in enumerate(features):
            for train, test in folds:
                clf = classifier(pca, seed).fit(x[train], y[train])
                acc[t] += balanced_accuracy(y[test], clf.predict(x[test]))
    return acc / len(folds)


def single_trial_folds(y, rng):
    """Stratified 10-fold split of the single trials (cfg.N_FOLDS)."""
    skf = StratifiedKFold(cfg.N_FOLDS, shuffle=True,
                          random_state=int(rng.integers(2 ** 31)))
    return list(skf.split(np.zeros(len(y)), y))


def unshuffled_folds(y):
    """Stratified 10-fold split without shuffling (the band analyses)."""
    return list(StratifiedKFold(cfg.N_FOLDS).split(np.zeros(len(y)), y))


def band_power(x, band, sfreq=cfg.SFREQ):
    """Morlet power averaged over the frequencies of `band` (cfg.BANDS).

    Computed one frequency at a time to bound memory; (n, n_ch, n_times)."""
    spec = cfg.BANDS[band]
    power = np.zeros(x.shape)
    for f in spec["freqs"]:
        p = tfr_array_morlet(x, sfreq, freqs=[float(f)],
                             n_cycles=spec["n_cycles"], output="power",
                             verbose="error")
        power += p[:, :, 0]
    return power / len(spec["freqs"])


def remove_evoked(x, y):
    """Every trial minus the leave-one-out ERP of its class.

    For trial i of class c: x_i - mean(x_j, j in c, j != i). (n, ...)"""
    out = np.empty_like(x)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = len(idx)
        total = x[idx].sum(axis=0)
        out[idx] = x[idx] - (total - x[idx]) / (n - 1)
    return out


def decode_broadband(x, y, rng):
    """Balanced accuracy per window of single-trial voltages."""
    feats = windows(x)
    return cross_validate(feats, y, single_trial_folds(y, rng), pca=True,
                          seed=int(rng.integers(2 ** 31)))


def decode_band(x, y, band):
    """AUC per sample of single-trial band power."""
    feats = band_power(x, band).transpose(2, 0, 1)
    return band_auc(feats, y, unshuffled_folds(y))


def decode_induced_band(x, y, band):
    """AUC per sample of the band power of the non-phase-locked activity
    (remove_evoked), decoded like decode_band."""
    return decode_band(remove_evoked(x, y), y, band)


def rng_for(analysis, participant, condition):
    """The random generator of one analysis, participant and condition.

    Seeded from cfg.SEED and the three indices, so every result can be
    recomputed on its own and in any order."""
    a = cfg.ANALYSES.index(analysis)
    p = int(participant.split("-")[1])
    c = cfg.CONDITIONS.index(condition)
    return np.random.default_rng([cfg.SEED, a, p, c])


def run_participant(analysis, participant, epochs):
    """Decoding accuracy of both conditions for one participant.

    Returns {condition: (n_times,) score (balanced accuracy for broadband,
    AUC otherwise), "n_<condition>": trials per side}. `analysis` is
    "broadband", a band name, or "induced_<band>"."""
    from .data import condition_data
    out = {}
    for cond in cfg.CONDITIONS:
        x, y = condition_data(epochs, cond)
        rng = rng_for(analysis, participant, cond)
        if analysis == "broadband":
            acc = decode_broadband(x, y, rng)
        elif analysis in cfg.BANDS:
            acc = decode_band(x, y, analysis)
        elif analysis.startswith("induced_"):
            acc = decode_induced_band(x, y, analysis.split("_", 1)[1])
        else:
            raise ValueError(f"unknown analysis {analysis!r}")
        out[cond] = acc
        out[f"n_{cond}"] = np.bincount(y)
    return out


def run_control(analysis, participant):
    """Decoding accuracy of a control analysis (cfg.CONTROL_ANALYSES) for one
    participant, with the broadband classifier.

    Returns {set: (n_windows,) balanced accuracy, "n_<set>": trials per
    side}, the sets being "first"/"second" or "preview"."""
    from . import data as D
    a = 100 + list(cfg.CONTROL_ANALYSES).index(analysis)
    p = int(participant.split("-")[1])
    out = {}
    if analysis == "presentation":
        ep = D.read_epochs(participant)
        table = D.trials(participant)
        sets = {k: D.presentation_data(ep, table, k)
                for k in cfg.CONTROL_ANALYSES[analysis]}
    elif analysis == "preview_interval":
        ep = D.read_epochs(participant, desc=cfg.PREVIEW_DESC)
        sets = {"preview": D.condition_data(ep, "preview")}
    else:
        raise ValueError(f"unknown control analysis {analysis!r}")
    for c, (name, (x, y)) in enumerate(sets.items()):
        rng = np.random.default_rng([cfg.SEED, a, p, c])
        out[name] = decode_broadband(x, y, rng)
        out[f"n_{name}"] = np.bincount(y)
    return out
