#!/usr/bin/env python3
"""
Re-epoch the one participant whose original epochs were made with the wrong
event codes (laboratory code G0001, released as sub-01).

This script is included for transparency; it needs the participant's cleaned
continuous recording (c_eeg_G0001_cleaned_raw.fif), which is not released.

What went wrong originally
--------------------------
The epochs were made with mne.events_from_annotations(raw) and the default
event_id="auto". That maps BrainVision trigger annotations ("Stimulus/S 11")
to their trigger numbers only if every annotation is of that kind. This
recording holds two pieces joined together, and the join is marked by "BAD
boundary" and "EDGE boundary" annotations, so MNE numbered the annotation
types 1, 2, 3, ... instead (S 3 -> 1, S 11 -> 2, S 12 -> 3, ...). Epoching
with the trigger numbers of the other participants' code table then epoched
the wrong trigger types: S 11 (preview, original, face left) not at all, and
S 51 (a foil without a face) instead.

What this script does
---------------------
Exactly the original epoching (700 to 1900 ms after the trial trigger,
baseline 700-800 ms, i.e. -100 to 0 ms before the target; peak-to-peak
rejection above 300 uV; resampling to 200 Hz), but with the triggers read as
their numbers. It first re-creates the original epochs from the same
recording with the original automatic numbering and checks they are the same
(same events, same rejections, same data up to the single-precision storage
of the original file), so that the only difference to the original is the
corrected event codes.

    python code/reepoch_g0001.py RAW ORIGINAL_EPOCHS OUT
    python code/reepoch_g0001.py --preview RAW ORIGINAL_PREVEPOCHS OUT

--preview does the same for the preview-locked epochs of Supplemental Note 2
(-100 to 700 ms around the trial trigger, baseline -100 to 0 ms; the original
file is c_eeg_G0001_prevepochs.fif).

OUT is written in the format of the laboratory's other epoch files and can be
given to export_data.py with --replace.
"""

import argparse
import re

import mne
import numpy as np

from eegfaces import config as cfg

TMIN, TMAX = 0.7, 1.9           # s after the trial trigger
BASELINE = (0.7, 0.8)
PREVIEW_TMIN, PREVIEW_TMAX = -0.1, 0.7
PREVIEW_BASELINE = (-0.1, 0.0)
REJECT = dict(eeg=300e-6)
SFREQ = 200.0
# The event names of the laboratory's epoch files (nominal face side, before
# mirroring; see config.EVENT_ID for the on-screen side).
LAB_EVENT_ID = {"prev_left": 11, "no_prev_left": 12, "prev_right": 21,
                "no_prev_right": 22, "prev_left_mir": 31,
                "no_prev_left_mir": 32, "prev_right_mir": 41,
                "no_prev_right_mir": 42}


def trigger_number(description):
    """The trigger number of a "Stimulus/S nn" annotation, else None (which
    events_from_annotations leaves out)."""
    m = re.fullmatch(r"Stimulus/S\s*(\d+)", description)
    return int(m.group(1)) if m else None


def epoch(raw, events, event_id, preview=False):
    """Epochs with the laboratory's parameters (target- or preview-locked)."""
    tmin, tmax, base = ((PREVIEW_TMIN, PREVIEW_TMAX, PREVIEW_BASELINE)
                        if preview else (TMIN, TMAX, BASELINE))
    return mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                      baseline=base, reject=REJECT, preload=True,
                      verbose="error").resample(SFREQ, verbose="error")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw", help="c_eeg_G0001_cleaned_raw.fif")
    ap.add_argument("original", help="the original c_eeg_G0001_epochs.fif")
    ap.add_argument("out", help="output file (…_epochs.fif)")
    ap.add_argument("--preview", action="store_true",
                    help="preview-locked epochs (…_prevepochs.fif)")
    args = ap.parse_args()

    raw = mne.io.read_raw_fif(args.raw, preload=True, verbose="error")
    original = mne.read_epochs(args.original, preload=True, verbose="error")

    # 1. the original epochs, re-created with the original numbering
    events, auto = mne.events_from_annotations(raw, verbose="error")
    again = epoch(raw, events, original.event_id, args.preview)
    assert np.array_equal(again.events, original.events)
    assert again.drop_log == original.drop_log
    assert np.allclose(again.get_data(), original.get_data(), rtol=0,
                       atol=1e-10)
    print("original epochs re-created (automatic codes: "
          + ", ".join(f"{k.split('/')[-1]}->{v}" for k, v in auto.items())
          + ")")

    # 2. the same epoching with the trigger numbers as event codes
    events, _ = mne.events_from_annotations(raw, event_id=trigger_number,
                                            verbose="error")
    fixed = epoch(raw, events, LAB_EVENT_ID, args.preview)
    counts = {k: int((fixed.events[:, 2] == v).sum())
              for k, v in LAB_EVENT_ID.items()}
    n_face = sum(1 for d in raw.annotations.description
                 if trigger_number(d) in set(LAB_EVENT_ID.values()))
    print(f"{len(fixed)} of {n_face} face trials kept: {counts}")
    assert set(np.unique(fixed.events[:, 2])) == set(LAB_EVENT_ID.values())
    n_times = cfg.PREVIEW_N_TIMES if args.preview else cfg.N_TIMES
    assert len(fixed.times) == n_times
    fixed.save(args.out, fmt="single", overwrite=True, verbose="error")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
