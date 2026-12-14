#!/usr/bin/env python3
"""
Pixel-wise similarity between each scene's faceless preview and its target
(Results; Supplemental Note 5).

This script computes data/behaviour/pixel_similarity.tsv from the stimulus
images, which are not part of the dataset but available on OSF
(https://doi.org/10.17605/OSF.IO/7WXQ4).
The folder holds <id>_<side>_<gender>_no.png (preview)
and <id>_<side>_<gender>_with.png (target) for the original image versions,
in any subfolders.

Each image is read as RGB, resized to 800 x 600 pixels and flattened; the
similarity is the cosine of the angle between the two pixel vectors.

    python code/compute_pixel_similarity.py /path/to/stimuli [OUT.tsv]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from eegfaces import config as cfg

SIZE = (800, 600)
NAME = re.compile(r"(\d+)_([lr])_([mf])_(no|with)\.png")


def pixels(path):
    img = Image.open(path).convert("RGB").resize(SIZE)
    return np.asarray(img, dtype=np.float64).ravel()


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def similarities(stimuli):
    """DataFrame of image_id and cosine_similarity for every scene."""
    files = {}
    for p in Path(stimuli).rglob("*.png"):
        m = NAME.fullmatch(p.name)
        if m:
            files[(int(m.group(1)), m.group(4))] = p
    ids = sorted({i for i, _ in files})
    missing = [i for i in ids if (i, "no") not in files or
               (i, "with") not in files]
    if missing:
        raise ValueError(f"scenes without a preview/target pair: {missing}")
    return pd.DataFrame({
        "image_id": ids,
        "cosine_similarity": [cosine(pixels(files[(i, "no")]),
                                     pixels(files[(i, "with")]))
                              for i in ids]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stimuli")
    ap.add_argument("out", nargs="?",
                    default=cfg.BEHAVIOUR / "pixel_similarity.tsv")
    args = ap.parse_args()
    sim = similarities(args.stimuli)
    sim.to_csv(args.out, sep="\t", index=False, float_format="%.10g")
    Path(args.out).with_suffix(".json").write_text(json.dumps({
        "image_id": {"Description": "Scene number, as in trials.tsv."},
        "cosine_similarity": {"Description": "Cosine similarity of the "
                              "pixel values (RGB, 800 x 600) of the faceless "
                              "preview and the target image (original "
                              "version); see code/compute_pixel_similarity.py"
                              "."}}, indent=2) + "\n")
    print(f"{len(sim)} scenes -> {args.out}")


if __name__ == "__main__":
    main()
