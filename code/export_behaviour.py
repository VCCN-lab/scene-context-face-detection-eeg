"""
Export the behavioural face-localisation study (N = 24) from the lab's raw
result files to the pseudonymised trial table released in data/behaviour/.

This script documents how the released behavioural data were made; it needs
the raw files, which are not released. Each participant's last block file
(<code>_Block8_Part_<list>.mat) holds all 784 trials. The trial table keeps
only what the analyses use: no initials, file paths, dates, age, sex or
handedness are written.

    python code/export_behaviour.py /path/to/results

The pixel similarities in the same folder are made by
compute_pixel_similarity.py.

Participants are numbered in the order of their lab codes' session numbers
(the number at the end of the code); the mapping is not written anywhere.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from eegfaces import config as cfg

OUT = cfg.DATA / "behaviour"
N_TRIALS = 784


def session_number(folder):
    """The session number at the end of a lab code, e.g. 'AB1_noEt' -> 1."""
    return int(re.match(r"[A-Za-z]+(\d+)_", folder.name).group(1))


def is_grey_preview(path):
    """True for the grey-screen (no-preview) trials. The preview path of these
    trials is a char array naming graypreview.png; that of the preview trials
    is a MATLAB string object, which scipy cannot read."""
    return (isinstance(path, np.ndarray) and path.dtype.kind == "U"
            and "graypreview" in str(path[0]))


def trial_table(mat_file):
    """The 784 trials of one participant as a DataFrame."""
    res = loadmat(mat_file)["Results"]
    field = lambda name: res[name][0, 0][0]  # noqa: E731
    images = [str(p[0, 2][0]) for p in field("ImPath")]
    rt = field("RT").astype(float)
    response = field("Response").astype(float)
    missed = rt <= 0                    # no response: RT 0, response coded 0
    rt[missed] = np.nan
    response[missed] = np.nan
    t = pd.DataFrame({
        "trial": np.arange(1, N_TRIALS + 1),
        "image": images,
        "image_id": [int(re.match(r"(\d+)_", i).group(1)) for i in images],
        "image_version": ["mirrored" if "mirrored" in i else "original"
                          for i in images],
        "condition": ["no_preview" if is_grey_preview(p) else "preview"
                      for p in field("PrPath")],
        "face_side": np.where(field("Side") == 0, "left", "right"),
        "face_gender": np.where(field("Gender") == 0, "male", "female"),
        "response": pd.Series(response).map({0: "left", 1: "right"}),
        "correct": field("Correct").astype(int),
        "rt": rt,
    })
    # consistency checks against the file names and the design
    assert len(t) == N_TRIALS
    assert (t.condition == "preview").sum() == N_TRIALS // 2
    side_in_name = t.image.str.extract(r"^\d+_([lr])_")[0].map(
        {"l": "left", "r": "right"})
    flipped = side_in_name.where(t.image_version == "original",
                                 side_in_name.map({"left": "right",
                                                   "right": "left"}))
    assert (flipped == t.face_side).all()
    gender_in_name = t.image.str.extract(r"^\d+_[lr]_([mf])_")[0].map(
        {"m": "male", "f": "female"})
    assert (gender_in_name == t.face_gender).all()
    answered = t.response.notna()
    assert ((t.response == t.face_side)[answered]
            == t.correct[answered].astype(bool)).all()
    assert t.image_id.nunique() == N_TRIALS
    return t


def main(raw):
    folders = sorted((p for p in Path(raw).iterdir()
                      if p.is_dir() and p.name.endswith("_noEt")),
                     key=session_number)
    rows, parts = [], []
    for i, folder in enumerate(folders, start=1):
        (mat,) = folder.glob("*_Block8_Part_*.mat")
        pid = f"sub-{i:02d}"
        t = trial_table(mat)
        t.insert(0, "participant_id", pid)
        rows.append(t)
        parts.append({"participant_id": pid, "stimulus_list":
                      int(re.search(r"Part_(\d)", mat.name).group(1))})
    trials = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    trials.to_csv(OUT / "trials.tsv", sep="\t", index=False, na_rep="n/a")
    pd.DataFrame(parts).to_csv(OUT / "participants.tsv", sep="\t",
                               index=False)
    (OUT / "trials.json").write_text(json.dumps({
        "participant_id": {"Description": "Pseudonymised participant ID of "
                           "the behavioural study (not the EEG participants' "
                           "IDs)."},
        "trial": {"Description": "Trial number in presentation order."},
        "image": {"Description": "Stimulus file name: <image_id>_<face side "
                  "in the original image>_<face gender>[_mirrored]_with.png."},
        "image_id": {"Description": "Scene number (1-784); the original and "
                     "mirrored version share it."},
        "image_version": {"Levels": {"original": "as photographed",
                                     "mirrored": "horizontally mirrored"}},
        "condition": {"Levels": {"preview": "faceless preview of the scene",
                                 "no_preview": "grey screen"}},
        "face_side": {"Description": "Side of the screen the face appeared "
                      "on (after mirroring)."},
        "face_gender": {"Levels": {"male": "male face",
                                   "female": "female face"}},
        "response": {"Description": "Side reported; n/a if no response."},
        "correct": {"Description": "1 if the response matched face_side."},
        "rt": {"Description": "Response time from target onset.",
               "Units": "s"},
    }, indent=2) + "\n")
    (OUT / "participants.json").write_text(json.dumps({
        "participant_id": {"Description": "Pseudonymised participant ID."},
        "stimulus_list": {"Description": "Counterbalancing list (1-4): "
                          "which image version appeared with which "
                          "condition."},
    }, indent=2) + "\n")
    print(f"wrote {len(folders)} participants, {len(trials)} trials to {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw", help="folder with the <code>_noEt folders")
    main(ap.parse_args().raw)
