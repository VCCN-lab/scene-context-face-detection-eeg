"""
Every choice that affects a reported number, in one place.

Nothing here is inferred at run time: if a value determines a figure or a
statistic, it is written down explicitly so a reader can see it and change it.
The analysis follows the Methods of the manuscript; where the Methods leave a
detail open, the choice made is stated next to the value.
"""

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent


def data_root(environ=os.environ):
    """The released dataset: $EEGFACES_DATA if set, else <repo>/data."""
    return Path(environ.get("EEGFACES_DATA", ROOT / "data"))


# The released dataset is read only. Its derivatives are nested in it, as BIDS
# derivative datasets. Scripts write their results to OUTPUT, and readers of
# cached results prefer a result in OUTPUT over the released one
# (data.results_path).
DATA = data_root()
DERIVATIVES = DATA / "derivatives"
EPOCHS = DERIVATIVES / "preprocessed"
OUTPUT = ROOT / "derivatives"
FIGURES = ROOT / "figures"

# The published Zenodo record that download.fetch() unpacks into <repo>/data.
ZENODO_DOI = "10.5281/zenodo.25074710"
ZENODO_URL = f"doi:{ZENODO_DOI}/data.zip"
ZENODO_HASH = "md5:4e4e478b374cfd80de21cc4c8f41cbe0"

TASK = "facedetection"
N_PARTICIPANTS = 43
N_SCENES = 784                  # each shown twice: as recorded and mirrored

# Participants left out of the group analyses (their epochs would still be
# released and decoded). None: sub-01's original epochs had been made with the
# wrong event codes, and it was re-epoched from its continuous recording with
# the correct ones (code/reepoch_g0001.py; see the dataset README).
EXCLUDE_PARTICIPANTS = set()

# ---------------------------------------------------------------- the epochs
# Target-locked epochs, -100 to 1095 ms at 200 Hz (240 samples), band-pass
# 0.1-100 Hz, average reference, ICA-cleaned, baseline -100 to 0 ms, epochs
# with a peak-to-peak amplitude above 300 uV rejected. See export_data.py.
SFREQ = 200.0
TMIN = -0.1
N_TIMES = 240
TIMES = TMIN + np.arange(N_TIMES) / SFREQ          # seconds, stimulus-locked

# Preview-locked epochs (Supplemental Note 2): -100 to 695 ms around the
# onset of the preview (or grey screen), 160 samples, baseline -100 to 0 ms,
# otherwise processed like the target-locked epochs. The target followed at
# 800 ms. Stored next to the target-locked epochs with desc-previewlocked.
PREVIEW_DESC = "previewlocked"
PREVIEW_N_TIMES = 160
PREVIEW_TIMES = TMIN + np.arange(PREVIEW_N_TIMES) / SFREQ

# The 63 EEG channels. The recordings also hold a photodiode channel ("photo"),
# which is not EEG and is not part of the released data.
N_CHANNELS = 63

# Trigger codes of the face trials. The tags name the condition, whether the
# image was shown as recorded or horizontally mirrored, and the side on which
# the face appeared ON SCREEN. Mirroring moves the face to the other side, so
# e.g. trigger 31 (image with the face on the left, mirrored) is a face on the
# right. Foil trials (no face) are not part of the released epochs.
EVENT_ID = {
    "preview/original/left": 11,
    "no_preview/original/left": 12,
    "preview/original/right": 21,
    "no_preview/original/right": 22,
    "preview/mirrored/right": 31,
    "no_preview/mirrored/right": 32,
    "preview/mirrored/left": 41,
    "no_preview/mirrored/left": 42,
}
CONDITIONS = ("preview", "no_preview")
COND_LABEL = {"preview": "Preview", "no_preview": "No preview",
              "first": "First presentation",
              "second": "Second presentation"}
SIDES = ("left", "right")                          # class 0, class 1

# ---------------------------------------------------------------- decoding
# Single trials, stratified N_FOLDS-fold cross-validation (shuffled, seeded).
# Within each training fold: standardisation, PCA keeping PCA_VARIANCE of the
# variance (broadband only), linear SVM (liblinear, squared hinge loss).
# The score is the balanced accuracy (mean of the two classes' accuracies,
# equal to the area under the ROC curve of the predicted labels).
#
# SVM_C: regularization of the broadband linear SVM. The frequency bands use
# an RBF-kernel SVM (eegfaces.decoding.band_classifier).
SVM_C = 0.001
SVM_MAX_ITER = 20000
N_FOLDS = 10
PCA_VARIANCE = 0.99
SEED = 20261208

# Broadband sliding window: 10 samples (50 ms at 200 Hz), advanced in 5 ms
# steps. Window w covers samples w ... w + 9 and is labelled by the time of its
# CENTRE (sample w + 4.5), so a value at t reflects data from t - 22.5 ms to
# t + 22.5 ms. Frequency bands are decoded at every sample (cfg.TIMES).
WINDOW = 10
BROADBAND_TIMES = TIMES[: N_TIMES - WINDOW + 1] + (WINDOW - 1) / 2 / SFREQ
CHANCE = 0.5

# Time-frequency decoding. Morlet power of every single trial, averaged over
# the frequencies of the band (1 Hz steps; beta in 2 Hz steps from 14 to 28
# Hz), decoded at every sample. Theta uses 2 cycles because a 6-cycle wavelet
# at 4 Hz is longer than the epoch. No
# padding is applied: values within roughly half a wavelet of either epoch
# edge mix in the edge, equally in both conditions.
BANDS = {
    "theta": dict(freqs=np.arange(4, 8), n_cycles=2),
    "alpha": dict(freqs=np.arange(8, 14), n_cycles=6),
    "beta": dict(freqs=np.arange(14, 30, 2), n_cycles=6),
    "gamma": dict(freqs=np.arange(31, 41), n_cycles=6),
}

# The induced-only control (Supplemental Note 4): the phase-locked response is
# removed from every trial before the Morlet transform (each trial minus the
# leave-one-out ERP of its side and condition), and the remaining
# non-phase-locked band power is decoded like the main band analysis.
INDUCED_BANDS = ("alpha", "beta")

ANALYSES = (["broadband"] + list(BANDS)
            + [f"induced_{b}" for b in INDUCED_BANDS])


# Control analyses with the broadband classifier (window centres):
# * "presentation" (Supplemental Note 1): face side decoded separately from
#   the first and the second presentation of the scenes, conditions pooled
#   (code/export_presentation.py labels the trials).
# * "preview_interval" (Supplemental Note 2): the eventual face side decoded
#   from the preview-locked epochs of the preview condition.
CONTROL_ANALYSES = {"presentation": ("first", "second"),
                    "preview_interval": ("preview",)}
PREVIEW_BROADBAND_TIMES = (PREVIEW_TIMES[: PREVIEW_N_TIMES - WINDOW + 1]
                           + (WINDOW - 1) / 2 / SFREQ)

# Participants left out of the preview-interval analysis. None: sub-01's
# preview-locked epochs, like its target-locked ones, were re-made from its
# continuous recording with the correct event codes (code/reepoch_g0001.py).
PREVIEW_EXCLUDE = set()


def decoding_times(analysis):
    """The time axis (s) of an analysis' results: window centres for the
    broadband signal and the controls, samples for band power."""
    if analysis == "preview_interval":
        return PREVIEW_BROADBAND_TIMES
    if analysis in ("broadband", "presentation"):
        return BROADBAND_TIMES
    return TIMES


# ---------------------------------------------------------------- statistics
# Sign-permutation tests with cluster-based correction across time
# (mne.stats.permutation_cluster_1samp_test): cluster-forming threshold at
# p < CLUSTER_ALPHA (one-sided against chance, two-sided for condition
# differences), cluster mass = sum of t, N_PERMUTATIONS sign flips.
N_PERMUTATIONS = 5000
CLUSTER_ALPHA = 0.05
ALPHA = 0.05
STATS_SEED = 20261208

# Effect size: Cohen's dz = mean / SD (ddof = 1) across participants, at each
# time point. Clusters report the largest |dz| inside the cluster and the dz of
# the cluster-averaged values.

# ------------------------------------------------- evoked-response analyses
# Contralateral minus ipsilateral activity over posterior electrodes.
LEFT_POSTERIOR = ("PO7", "PO3", "O1")
RIGHT_POSTERIOR = ("PO8", "PO4", "O2")

# Peak analysis (Supplemental Note 6): each participant's highest broadband
# decoding accuracy within an early and a late window of window-centre times,
# compared between conditions. The two amplitude tests are Bonferroni
# corrected.
PEAK_WINDOWS = {"early": (0.0, 0.3), "late": (0.3, 0.8)}

# Figure colours, matching the published figures.
C_PREVIEW = (239 / 255, 67 / 255, 53 / 255)
C_NO_PREVIEW = (240 / 255, 230 / 255, 140 / 255)
C_FIRST = (118 / 255, 42 / 255, 131 / 255)        # Fig. S1: purple
C_SECOND = (33 / 255, 102 / 255, 172 / 255)       # Fig. S1: blue
C_INDUCED = (49 / 255, 104 / 255, 176 / 255)      # Fig. S4c-d: blue
C_EVOKED = (150 / 255, 150 / 255, 150 / 255)     # Fig. S4c-d: grey

# ------------------------------------------------------ behavioural study
# The face-localisation study (N = 24, data/behaviour/). Response times are
# averaged over all answered trials, correct or not (as published); trials
# without a response are left out. Effect sizes: Cohen's d_av (mean
# difference / average of the two conditions' SDs, as published) and dz.
BEHAVIOUR = DATA / "behaviour"
# Image-level split-half reliability: participants are split at random into
# two halves of 12, per-image mean RTs are correlated between the halves, the
# correlation is averaged over N_SPLITS splits and Spearman-Brown corrected.
N_SPLITS = 1000
# Pixel similarity analysis: per-image preview effect (no-preview minus
# preview mean RT, correct trials, as published) correlated with the preview-
# target cosine similarity (Pearson, over the 784 scenes).
