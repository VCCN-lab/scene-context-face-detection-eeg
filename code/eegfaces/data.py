"""
Reading the released dataset.

The analyses read one file per participant: the cleaned, target-locked epochs
in data/derivatives/preprocessed/sub-<ID>/eeg/. Condition and face side are
read from the event tags (config.EVENT_ID), never from raw trigger numbers, so
no participant needs special treatment.
"""

import functools

import mne
import numpy as np
import pandas as pd

from . import config as cfg


def results_path(kind, name):
    """A cached result: the rerun's in cfg.OUTPUT if present, else the
    released one in cfg.DERIVATIVES. `kind` is the derivative folder, e.g.
    "decoding/broadband"."""
    fresh = cfg.OUTPUT / kind / name
    return fresh if fresh.exists() else cfg.DERIVATIVES / kind / name


@functools.lru_cache(maxsize=None)
def participants():
    """participants.tsv as a DataFrame."""
    return pd.read_csv(cfg.DATA / "participants.tsv", sep="\t")


def participant_ids(apply_exclusions=True):
    """Sorted participant IDs, by default without cfg.EXCLUDE_PARTICIPANTS."""
    ids = sorted(participants()["participant_id"])
    if apply_exclusions:
        ids = [i for i in ids if i not in cfg.EXCLUDE_PARTICIPANTS]
    return ids


def decoding_results(analysis, apply_exclusions=True):
    """(preview, no_preview) accuracy arrays (participants x windows) of one
    decoding analysis, in participant_ids() order.

    Reads a rerun's results from cfg.OUTPUT where present, else the released
    ones. Raises if any participant's result is missing."""
    prev, noprev = [], []
    for pid in participant_ids(apply_exclusions):
        path = results_path(f"decoding/{analysis}", f"{pid}.npz")
        if not path.exists():
            raise FileNotFoundError(f"no {analysis} result for {pid}; run "
                                    "run_decoding.py first")
        r = np.load(path)
        prev.append(r["preview"])
        noprev.append(r["no_preview"])
    return np.stack(prev), np.stack(noprev)


def epochs_path(participant, root=None, desc="preproc"):
    """Path of a participant's epochs file; desc=cfg.PREVIEW_DESC for the
    preview-locked epochs."""
    root = cfg.EPOCHS if root is None else root
    return (root / participant / "eeg"
            / f"{participant}_task-{cfg.TASK}_desc-{desc}_epo.fif")


def read_epochs(participant, root=None, desc="preproc"):
    """The participant's epochs (preloaded, EEG channels only)."""
    ep = mne.read_epochs(epochs_path(participant, root, desc), preload=True,
                         verbose="error")
    return ep.pick("eeg")


def trials(participant, root=None, desc="preproc"):
    """The participant's trial table: every face trial in presentation order,
    with condition, image version, face side, whether it was kept and, where
    exported, the scene and its presentation (first/second)."""
    root = cfg.EPOCHS if root is None else root
    infix = "" if desc == "preproc" else f"_desc-{desc}"
    f = (root / participant / "eeg"
         / f"{participant}_task-{cfg.TASK}{infix}_trials.tsv")
    return pd.read_csv(f, sep="\t", na_filter=False)


def kept_trials(epochs, table):
    """The rows of a trial table that are in `epochs`, in epoch order; checks
    that their triggers agree."""
    kept = table[table["kept"] == 1].reset_index(drop=True)
    if not np.array_equal(kept["trigger"].to_numpy(), epochs.events[:, 2]):
        raise ValueError("trial table and epochs disagree")
    return kept


def presentation_data(epochs, table, presentation):
    """(X, y) of the first or second presentations, both conditions: y is 0
    for a face on the left and 1 for a face on the right of the screen."""
    kept = kept_trials(epochs, table)
    sel = (kept["presentation"] == presentation).to_numpy()
    y = (kept["face_side"] == cfg.SIDES[1]).to_numpy().astype(int)[sel]
    return epochs.get_data(copy=True)[sel], y


def condition_data(epochs, condition):
    """(X, y) of one condition: X is (n_trials, n_channels, n_times), y is 0
    for a face on the left and 1 for a face on the right of the screen."""
    parts, labels = [], []
    for k, side in enumerate(cfg.SIDES):
        x = epochs[f"{condition}/{side}"].get_data(copy=True)
        parts.append(x)
        labels.append(np.full(len(x), k))
    return np.concatenate(parts), np.concatenate(labels)
