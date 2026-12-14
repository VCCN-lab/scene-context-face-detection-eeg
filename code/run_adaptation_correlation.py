#!/usr/bin/env python3
"""
Does global response suppression predict the preview effect on decoding?
(Results; Supplemental Note 3.)

The time windows are the significant preview minus no-preview clusters of the
broadband decoding analysis, taken from the data rather than typed in. Within
each window, every participant's GFP suppression (no preview minus preview) and
decoding advantage (preview minus no preview) are averaged over time and
correlated across participants (Pearson).

Decoding values are labelled by window centre and GFP by sample time; a window
selects the decoding windows centred inside it and the GFP samples inside it.

Writes derivatives/stats/adaptation_correlation.tsv.

Run: python3 run_adaptation_correlation.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import stats as S
import run_evoked_responses as EVR


def main():
    """Print and save the correlations."""
    prev, noprev = D.decoding_results("broadband")
    keep = D.participant_ids()
    ids, m = EVR.measures()
    sel = np.isin(ids, keep)
    gfp_supp = m["gfp_no_preview"][sel] - m["gfp_preview"][sel]
    clusters = S.cluster_table(prev - noprev, cfg.BROADBAND_TIMES, 0,
                               "preview - no_preview")
    rows = []
    for c in clusters.itertuples():
        w = (c.start_ms / 1000 - 1e-9, c.end_ms / 1000 + 1e-9)
        dec = (prev - noprev)[:, S.window_mask(cfg.BROADBAND_TIMES, w)]
        gfp = gfp_supp[:, S.window_mask(cfg.TIMES, w)]
        r, p = stats.pearsonr(gfp.mean(axis=1), dec.mean(axis=1))
        rows.append(dict(window_ms=f"{c.start_ms:.0f}-{c.end_ms:.0f}",
                         decoding_effect=c.direction, n=len(dec), r=r, p=p))
        print(f"{c.start_ms:5.0f}-{c.end_ms:5.0f} ms ({c.direction} decoding "
              f"difference): r({len(dec) - 2}) = {r:+.3f}, p = {p:.3f}")
    if not rows:
        print("no significant preview - no-preview decoding cluster")
    out = cfg.OUTPUT / "stats"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "adaptation_correlation.tsv", sep="\t",
                              index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
