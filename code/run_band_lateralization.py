#!/usr/bin/env python3
"""
Lateralisation of alpha and beta power, split into its evoked and induced
parts (Supplemental Note 4).

Decoding face side from band power relies mostly on lateralised power. For
each participant, condition and band (config.INDUCED_BANDS), over the
posterior electrodes of the evoked analysis (config.LEFT_POSTERIOR,
RIGHT_POSTERIOR), the lateralisation index

    (contralateral - ipsilateral) / (contralateral + ipsilateral)

relative to the face side, averaged over the two sides, of three power
estimates (Morlet, as in the band decoding):

* total:   single-trial power, averaged over trials (what the decoding sees);
* induced: single-trial power after removing the phase-locked response
           (decoding.remove_evoked), averaged over trials;
* evoked:  power of the ERP (the average of the trials of one side).

Preview and no preview are compared with cluster-based sign-permutation
tests (two-sided), as is each condition against zero. Per-participant
waveforms go to derivatives/evoked/band_lateralization.npz (recomputed only
with --force), the clusters to derivatives/stats/band_lateralization.tsv.

Run: python3 run_band_lateralization.py [--force] [--jobs 8]
"""

import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import decoding as DEC
from eegfaces import stats as S

CACHE = "band_lateralization.npz"
KINDS = ("total", "induced", "evoked")


def lateralization(power, side):
    """Index of (n_channels, n_times) power over LEFT + RIGHT_POSTERIOR."""
    n = len(cfg.LEFT_POSTERIOR)
    left, right = power[:n].mean(0), power[n:].mean(0)
    contra, ipsi = (right, left) if side == 0 else (left, right)
    return (contra - ipsi) / (contra + ipsi)


def participant(pid):
    """{f"{band}/{kind}/{condition}": (n_times,) index} of one participant."""
    ep = D.read_epochs(pid).pick(list(cfg.LEFT_POSTERIOR)
                                 + list(cfg.RIGHT_POSTERIOR))
    out = {}
    for cond in cfg.CONDITIONS:
        x, y = D.condition_data(ep, cond)
        induced = DEC.remove_evoked(x, y)
        for band in cfg.INDUCED_BANDS:
            lat = {k: [] for k in KINDS}
            for side in (0, 1):
                sel = y == side
                p = {"total": DEC.band_power(x[sel], band).mean(0),
                     "induced": DEC.band_power(induced[sel], band).mean(0),
                     "evoked": DEC.band_power(
                         x[sel].mean(0, keepdims=True), band)[0]}
                for k in KINDS:
                    lat[k].append(lateralization(p[k], side))
            for k in KINDS:
                out[f"{band}/{k}/{cond}"] = np.mean(lat[k], axis=0)
    return out


def measures(force=False, jobs=1):
    """(ids, {key: participants x times}), cached."""
    released = D.results_path("evoked", CACHE)
    if not force and released.exists():
        r = np.load(released)
        return list(r["participants"]), {k: r[k] for k in r.files
                                         if k != "participants"}
    ids = D.participant_ids(apply_exclusions=False)
    per = Parallel(n_jobs=jobs)(delayed(participant)(p) for p in ids)
    out = {k: np.stack([r[k] for r in per]) for k in per[0]}
    path = cfg.OUTPUT / "evoked" / CACHE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, participants=np.array(ids), **out)
    return ids, out


def clusters(ids, m):
    """Cluster table of every band and power estimate."""
    sel = np.isin(ids, D.participant_ids())
    tables = []
    for band in cfg.INDUCED_BANDS:
        for kind in KINDS:
            prev = m[f"{band}/{kind}/preview"][sel]
            noprev = m[f"{band}/{kind}/no_preview"][sel]
            for label, x in [("preview - no_preview", prev - noprev),
                             ("preview vs 0", prev),
                             ("no_preview vs 0", noprev)]:
                tab = S.cluster_table(x, cfg.TIMES, 0, label)
                tab.insert(0, "power", kind)
                tab.insert(0, "band", band)
                tables.append(tab)
    return pd.concat(tables, ignore_index=True)


def main():
    """Compute, test, print and save."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 1))
    args = ap.parse_args()
    ids, m = measures(args.force, args.jobs)
    table = clusters(ids, m)
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string(index=False))
    out = cfg.OUTPUT / "stats" / "band_lateralization.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
