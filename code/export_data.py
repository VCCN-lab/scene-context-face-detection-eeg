#!/usr/bin/env python3
"""
Convert the cleaned epochs into the dataset shipped in ../data.

This script is included for transparency: it documents exactly how the
laboratory's cleaned epoch files were turned into the released ones. It needs
those files, which are NOT part of this release (they carry recording dates and
laboratory participant codes); the released dataset is its output. Pass their
folder as an argument to re-run it.

Input
-----
One file per participant, c_eeg_G<code>_epochs.fif: band-pass 0.1-100 Hz,
interpolated bad channels, average reference, ICA, epochs locked to the trial
trigger (the preview / grey-screen onset) from 700 to 1895 ms, i.e. -100 to
1095 ms around the target, which appeared 800 ms after the trigger; baseline
-100 to 0 ms before the target; epochs with a peak-to-peak amplitude above
300 uV on any channel rejected; resampled to 200 Hz. Continuous-data cleaning
and epoching are documented in the laboratory notebooks (Preprocessing.ipynb,
Epoching.ipynb).

What it does
------------
* Event codes are re-derived from the recorded trigger annotations. In one
  participant (laboratory code G0001) the epochs' codes had been numbered
  automatically by mne.events_from_annotations and were offset by one trigger
  from the codes in the analysis code table; reading the triggers
  themselves removes the dependence on that numbering. Every epoch is matched
  to its trigger through the epochs' drop log, and the match is checked.
* Events are tagged with condition, image version and ON-SCREEN face side
  (config.EVENT_ID).
* Times are shifted by -800 ms, so that 0 is target onset.
* The photodiode channel, which is not EEG, is removed.
* Identifying information is removed: the recording date and time, the trigger
  annotations (their onsets are tied to the recording clock) and the file
  names. mne's anonymize() resets the measurement date and file identifiers.
* Participants are pseudonymised: the laboratory codes become sub-01 ...
  sub-43 in the order of the sorted numeric codes. The mapping is deliberately
  NOT written to the release.
* A trial table per participant lists every face trial in presentation order
  with its condition, image version, face side and whether it survived
  artefact rejection (and if not, the channels that exceeded the threshold).

Run: python3 export_data.py /path/to/cleaned_epoched_data \
         --replace /path/to/reepoched/c_eeg_G0001_epochs.fif
     python3 export_data.py /path/to/preview_epochs --preview

--preview exports the preview-locked epochs (c_eeg_G<code>_prevepochs.fif,
-100 to 695 ms around the preview onset, baseline -100 to 0 ms; Supplemental
Note 2) the same way, without the time shift, as
sub-XX_task-facedetection_desc-previewlocked_epo.fif with their own trial
table. G0001's laboratory preview-locked epochs had the same wrong event codes
as its target-locked ones; they were re-made by reepoch_g0001.py --preview and
are passed with --replace.

--replace substitutes a corrected file for the laboratory file with the same
code: G0001's epochs were re-made with the correct event codes by
reepoch_g0001.py. --only exports a subset (e.g. --only sub-01) and leaves the
other participants' files as they are.
"""

import argparse
import json
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegfaces import config as cfg

OUT = Path(__file__).resolve().parent.parent / "data"
TARGET_DELAY = 0.8          # s from the trial trigger to target onset
NON_EEG = ["photo"]
FACE_CODES = set(cfg.EVENT_ID.values())
TAGS = {code: name for name, code in cfg.EVENT_ID.items()}


def lab_code(path):
    """The numeric laboratory code in a file name c_eeg_G<code>_epochs.fif."""
    return int(re.search(r"_G(\d+)_(?:prev)?epochs", path.name).group(1))


def trigger(description):
    """Trigger number of an annotation such as "Stimulus/S 11"; None for
    annotations that are not triggers (e.g. "BAD boundary")."""
    m = re.fullmatch(r"Stimulus/S\s*(\d+)", description)
    return int(m.group(1)) if m else None


def triggers_of_epochs(epochs):
    """The trigger of every epoch in `epochs`, from the annotations.

    The drop log has one entry per event the epochs were created from, in
    time order. Those events are the annotations that
    mne.events_from_annotations turns into events by default: all except
    those starting with "BAD" or "EDGE" (boundaries). Besides the triggers
    this includes "New Segment" markers of recording restarts, whose trigger
    is -1 here. Kept epochs are the entries with an empty drop log. Returns
    (triggers of the kept epochs, triggers of all events)."""
    desc = [d for d in epochs.annotations.description
            if not re.match(r"(bad|edge)", d, re.IGNORECASE)]
    trig = np.array([-1 if trigger(d) is None else trigger(d) for d in desc])
    if len(trig) != len(epochs.drop_log):
        raise ValueError(f"{len(trig)} triggers but {len(epochs.drop_log)} "
                         "drop-log entries")
    kept = np.array([i for i, d in enumerate(epochs.drop_log) if not d])
    return trig[kept], trig


def check_codes(old, new):
    """The old event codes must map one-to-one onto the triggers; returns
    True if they were identical to them."""
    pairs = set(zip(old.tolist(), new.tolist()))
    if len({o for o, _ in pairs}) != len(pairs) or \
            len({n for _, n in pairs}) != len(pairs):
        raise ValueError(f"event codes do not map one-to-one: {sorted(pairs)}")
    return all(o == n for o, n in pairs)


def trial_table(epochs, all_triggers):
    """One row per face trial, in presentation order."""
    rows = []
    for trig, log in zip(all_triggers, epochs.drop_log):
        if trig not in FACE_CODES:
            continue
        cond, version, side = TAGS[trig].split("/")
        if not log:
            status, channels = "kept", "n/a"
        elif tuple(log) == ("IGNORED",):
            # never epoched: its trigger code was not among the epoched codes
            status, channels = "not_epoched", "n/a"
        else:
            status, channels = "rejected", ";".join(log)
        rows.append(dict(trial=len(rows) + 1, trigger=trig, condition=cond,
                         image_version=version, face_side=side,
                         kept=int(status == "kept"), status=status,
                         rejected_channels=channels))
    return pd.DataFrame(rows)


def convert(path, preview=False):
    """The anonymised, recoded epochs and the trial table of one file.

    `preview`: the file holds preview-locked epochs, which keep their time
    axis (cfg.PREVIEW_TIMES)."""
    ep = mne.read_epochs(path, preload=True, verbose="error")
    new, all_trig = triggers_of_epochs(ep)
    identical = check_codes(ep.events[:, 2], new)
    trials = trial_table(ep, all_trig)
    ep.events[:, 2] = new
    # epochs of non-face (foil) trials, epoched only where codes were offset
    foil = ~np.isin(new, list(FACE_CODES))
    n_foil = int(foil.sum())
    ep.event_id = {**{f"foil/{c}": int(c) for c in np.unique(new[foil])},
                   **{k: v for k, v in cfg.EVENT_ID.items() if v in new}}
    if n_foil:
        ep.drop(foil, reason="foil", verbose="error")
    # only the codes that occur (MNE requires it; see the dataset README)
    ep.event_id = {k: v for k, v in cfg.EVENT_ID.items()
                   if v in ep.events[:, 2]}
    if trials["kept"].sum() != len(ep):
        raise ValueError("trial table and epochs disagree")

    ep.drop_channels([c for c in NON_EEG if c in ep.ch_names])
    if not preview:
        ep.shift_time(-TARGET_DELAY, relative=True)
        # shift_time leaves the recorded baseline interval on the old clock;
        # the data are unchanged, only the description of the interval is
        # updated
        b0, b1 = ep.baseline
        ep.baseline = (round(b0 - TARGET_DELAY, 6),
                       round(b1 - TARGET_DELAY, 6))
    ep.anonymize()
    ep.set_annotations(None)
    if ep.info["meas_date"] is not None and ep.info["meas_date"].year > 2000:
        raise ValueError("measurement date survived anonymisation")
    times = cfg.PREVIEW_TIMES if preview else cfg.TIMES
    if len(ep.times) != len(times) or not np.allclose(ep.times, times):
        raise ValueError(f"unexpected time axis {ep.times[[0, -1]]}")
    if len(ep.ch_names) != cfg.N_CHANNELS:
        raise ValueError(f"{len(ep.ch_names)} channels")
    return ep, trials, identical, n_foil


def sidecars(participant_ids):
    """participants.tsv and the JSON descriptions of the dataset."""
    pd.DataFrame({"participant_id": participant_ids}).to_csv(
        OUT / "participants.tsv", sep="\t", index=False)
    (OUT / "participants.json").write_text(json.dumps({
        "participant_id": {"Description": "Pseudonymised participant ID."}},
        indent=2) + "\n")
    desc = dict(Name="Prior scene context and face detection: EEG",
                BIDSVersion="1.9.0", DatasetType="raw",
                License="CC-BY-4.0",
                Authors=["Sule Tasliyurt-Celebi", "Daniel Kaiser",
                         "Katharina Dobs"])
    (OUT / "dataset_description.json").write_text(
        json.dumps(desc, indent=2) + "\n")
    readme = Path(__file__).resolve().parent / "dataset_README.md"
    (OUT / "README.md").write_text(readme.read_text())
    deriv = dict(Name="Cleaned epochs (target- and preview-locked)",
                 BIDSVersion="1.9.0",
                 DatasetType="derivative",
                 GeneratedBy=[{"Name": "MNE-Python",
                               "Version": mne.__version__,
                               "Description": "see code/export_data.py"}])
    cfg.EPOCHS.mkdir(parents=True, exist_ok=True)
    (cfg.EPOCHS / "dataset_description.json").write_text(
        json.dumps(deriv, indent=2) + "\n")
    (cfg.EPOCHS / f"task-{cfg.TASK}_trials.json").write_text(json.dumps({
        "trial": {"Description": "Face trial number in presentation order "
                                 "(foil trials without a face omitted)."},
        "trigger": {"Description": "Trigger code; see code/eegfaces/config.py "
                                   "(EVENT_ID)."},
        "condition": {"Levels": {"preview": "faceless preview of the scene",
                                 "no_preview": "grey screen"}},
        "image_version": {"Levels": {"original": "as recorded",
                                     "mirrored": "horizontally mirrored"}},
        "face_side": {"Description": "Side of the screen the face appeared "
                                     "on (after mirroring)."},
        "kept": {"Description": "1 if the trial is in the epochs file."},
        "status": {"Levels": {
            "kept": "in the epochs file",
            "rejected": "peak-to-peak amplitude above 300 uV",
            "not_epoched": "never epoched (see the dataset README)"}},
        "rejected_channels": {"Description": "Channels exceeding the "
                                             "threshold in rejected epochs."},
        "scene": {"Description": "Number of the scene in the stimulus set "
                                 "(code/export_presentation.py)."},
        "presentation": {"Levels": {
            "first": "first presentation of the scene",
            "second": "second presentation (the other image version, in "
                      "the other condition)"}},
    }, indent=2) + "\n")


def main():
    """Export every participant and the dataset descriptions."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path,
                    help="folder holding c_eeg_G*_epochs.fif")
    ap.add_argument("--replace", type=Path, nargs="*", default=[],
                    help="corrected files replacing those with the same code")
    ap.add_argument("--only", nargs="*", help="export only these IDs")
    ap.add_argument("--preview", action="store_true",
                    help="export preview-locked epochs (c_eeg_G*_prevepochs)")
    args = ap.parse_args()

    kind = "prevepochs" if args.preview else "epochs"
    desc = cfg.PREVIEW_DESC if args.preview else "preproc"
    files = sorted(args.source.glob(f"c_eeg_G*_{kind}.fif"), key=lab_code)
    replace = {lab_code(f): f for f in args.replace}
    files = [replace.get(lab_code(f), f) for f in files]
    if len(replace) != sum(f in args.replace for f in files):
        raise ValueError("a replacement has no counterpart in the source")
    if len(files) != cfg.N_PARTICIPANTS:
        raise ValueError(f"expected {cfg.N_PARTICIPANTS} files, "
                         f"found {len(files)}")
    ids = [f"sub-{k:02d}" for k in range(1, len(files) + 1)]
    for sid, f in zip(ids, files):
        if args.only and sid not in args.only:
            continue
        ep, trials, identical, n_foil = convert(f, args.preview)
        dest = cfg.EPOCHS / sid / "eeg"
        dest.mkdir(parents=True, exist_ok=True)
        ep.save(dest / f"{sid}_task-{cfg.TASK}_desc-{desc}_epo.fif",
                fmt="single", overwrite=True, verbose="error")
        table = (f"{sid}_task-{cfg.TASK}_desc-{desc}_trials.tsv"
                 if args.preview else f"{sid}_task-{cfg.TASK}_trials.tsv")
        trials.to_csv(dest / table, sep="\t", index=False)
        note = "" if identical else "  (event codes re-derived from triggers"
        if not identical:
            n_missing = int((trials["status"] == "not_epoched").sum())
            note += f"; {n_foil} foil epochs dropped; {n_missing} face " \
                    "trials were never epoched)"
        print(f"  {sid}  {len(ep):5d} of {len(trials)} face trials kept{note}")
    if not args.preview:
        sidecars(ids)
    print(f"\nwrote {len(ids)} participants to {OUT}")


if __name__ == "__main__":
    main()
