#!/usr/bin/env python3
"""
Add the scene and its presentation (first or second) to the trial tables.

Every scene was shown twice, once as recorded and once mirrored, in different
conditions (Methods). Which of the two came first is needed for Supplemental
Note 1. The EEG triggers do not identify the scene, but the experiment's
PsychoPy log files do: for every trial they record the preview and target
image, in presentation order.

This script is included for transparency. Its input, the laboratory's
PsychoPy logs (<lab code>_<participant ID>_Face_Detection_EEG_*.log), is NOT
part of this release: the logs carry the participant's initials and birthday.
It writes two columns into every trial table in the released dataset:

  scene         the scene's number in the stimulus set (from the image file
                name; 784 scenes, numbered up to 802)
  presentation  "first" or "second" presentation of that scene

The trial tables list the face trials whose trigger was recorded; the logs
list every trial shown. The trigger each log trial should have sent is derived
from its image names (condition from the preview image, face side and
mirroring from the target image) and the two trigger sequences are aligned;
every recorded trigger must be matched, and the derived and recorded triggers
must agree throughout.

Run: python3 export_presentation.py /path/to/psychopy_logs
"""

import argparse
import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eegfaces import config as cfg
from eegfaces import data as D

TARGET = re.compile(r"(\d+)_([lr])_[mf](_mirrored)?_with\.png")
CODE = {("preview", "l", False): 11, ("no_preview", "l", False): 12,
        ("preview", "r", False): 21, ("no_preview", "r", False): 22,
        ("preview", "l", True): 31, ("no_preview", "l", True): 32,
        ("preview", "r", True): 41, ("no_preview", "r", True): 42}


def lab_code(path):
    """The numeric laboratory code at the start of a log file name."""
    return int(re.match(r"G(\d+)_", path.name).group(1))


def log_trials(path):
    """The face trials of one log, in presentation order: (trigger, scene).

    The main experiment's images are logged as "prev_2: image = '<file>'"
    and "target_2: image = '<file>'" (the practice trials use other
    components); trials without a face (Places365 foils) are skipped."""
    prev = targ = None
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r"\b(prev_2|target_2): image = '([^']+)'", line)
        if not m:
            continue
        if m.group(1) == "prev_2":
            prev = m.group(2)
            continue
        targ = m.group(2)
        hit = TARGET.search(targ)
        if hit is None:
            prev = None
            continue                                   # foil trial
        cond = "no_preview" if "graypreview" in prev else "preview"
        if cond == "preview" and not prev.endswith(
                targ.split("/")[-1].replace("_with.png", "_no.png")):
            raise ValueError(f"preview {prev} does not match target {targ}")
        scene, side, mirrored = hit.group(1), hit.group(2), bool(hit.group(3))
        rows.append((CODE[cond, side, mirrored], int(scene)))
        prev = None
    return rows


def presentation_order(rows):
    """'first' or 'second' for every (trigger, scene) row."""
    seen, out = set(), []
    for _, scene in rows:
        out.append("second" if scene in seen else "first")
        seen.add(scene)
    return out


def align(log_codes, eeg_codes):
    """Index into the log of every recorded trigger.

    The recorded sequence is the log's with some triggers missing, so the
    alignment is the longest common subsequence; it must cover every
    recorded trigger."""
    sm = difflib.SequenceMatcher(None, log_codes, eeg_codes, autojunk=False)
    idx = np.full(len(eeg_codes), -1)
    for a, b, n in sm.get_matching_blocks():
        idx[b:b + n] = np.arange(a, a + n)
    if (idx < 0).any():
        raise ValueError(f"{(idx < 0).sum()} recorded triggers have no "
                         "counterpart in the log")
    return idx


def annotate(table, rows):
    """The trial table with the scene and presentation columns added."""
    codes = [c for c, _ in rows]
    idx = align(codes, table["trigger"].tolist())
    order = presentation_order(rows)
    table = table.drop(columns=["scene", "presentation"], errors="ignore")
    table["scene"] = [rows[i][1] for i in idx]
    table["presentation"] = [order[i] for i in idx]
    return table, len(rows) - len(table)


def table_paths(participant):
    """The participant's trial tables (target- and preview-locked)."""
    folder = cfg.EPOCHS / participant / "eeg"
    return sorted(folder.glob(f"{participant}_task-{cfg.TASK}*_trials.tsv"))


def main():
    """Annotate every participant's trial tables."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", type=Path, help="folder holding the .log files")
    args = ap.parse_args()
    logs = sorted(args.logs.glob("G*_Face_Detection_EEG_*.log"),
                  key=lab_code)
    ids = D.participant_ids(apply_exclusions=False)
    if len(logs) != len(ids):
        raise ValueError(f"{len(logs)} logs for {len(ids)} participants")
    for pid, log in zip(ids, logs):
        rows = log_trials(log)
        if len(rows) != 2 * cfg.N_SCENES:
            raise ValueError(f"{pid}: {len(rows)} face trials in the log")
        for path in table_paths(pid):
            table, missing = annotate(
                pd.read_csv(path, sep="\t", na_filter=False), rows)
            table.to_csv(path, sep="\t", index=False)
            print(f"  {pid}  {path.name.split('_task-')[1]:40s} "
                  f"{len(table)} trials matched ({missing} triggers missing)")


if __name__ == "__main__":
    main()
