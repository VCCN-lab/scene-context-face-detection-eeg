#!/usr/bin/env python3
"""
The decoding controls of Supplemental Notes 1 and 2, with the broadband
classifier of Fig. 3b (eegfaces/decoding.py; times are window centres).

* presentation (Note 1, Fig. S1): face side decoded separately from the first
  and the second presentation of the scenes (conditions pooled). Tests: each
  against chance (one-sided) and first minus second (two-sided).
* preview_interval (Note 2, Fig. S2): the eventual face side decoded from the
  preview-locked epochs of the preview condition, -100 to 695 ms around the
  preview onset (the target followed at 800 ms). Test: against chance
  (one-sided), over the whole epoch.

Results per participant go to derivatives/decoding/<analysis>/<ID>.npz (a
participant whose file exists is skipped; --force recomputes), the cluster
table to derivatives/stats/control_decoding_clusters.tsv.

Runtime per participant: presentation about 6 CPU-minutes, preview_interval
about 2.

Run: python3 run_control_decoding.py [--analysis presentation ...] [--jobs 8]
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import decoding as DEC
from eegfaces import stats as S


def participants(analysis):
    """The participants of one control analysis."""
    ids = D.participant_ids()
    if analysis == "preview_interval":
        ids = [i for i in ids if i not in cfg.PREVIEW_EXCLUDE]
    return ids


def run_one(analysis, participant, force=False):
    """Decode one participant and write the result; return its path."""
    path = cfg.OUTPUT / "decoding" / analysis / f"{participant}.npz"
    if path.exists() and not force:
        return path
    t0 = time.time()
    res = DEC.run_control(analysis, participant)
    res["times"] = cfg.decoding_times(analysis)
    res["classifier"] = np.array(f"LinearSVC(C={cfg.SVM_C})")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, path)
    print(f"  {analysis:16s} {participant}  {time.time() - t0:6.0f} s",
          flush=True)
    return path


def results(analysis):
    """{set: participants x windows} of one control analysis."""
    out = {k: [] for k in cfg.CONTROL_ANALYSES[analysis]}
    for pid in participants(analysis):
        r = np.load(D.results_path(f"decoding/{analysis}", f"{pid}.npz"))
        for k in out:
            out[k].append(r[k])
    return {k: np.stack(v) for k, v in out.items()}


def clusters(analysis):
    """Cluster table of one control analysis."""
    res = results(analysis)
    times = cfg.decoding_times(analysis)
    tables = [S.cluster_table(x - cfg.CHANCE, times, 1, f"{k} > chance")
              for k, x in res.items()]
    if analysis == "presentation":
        tables.append(S.cluster_table(res["first"] - res["second"], times, 0,
                                      "first - second"))
    table = pd.concat(tables, ignore_index=True)
    table.insert(0, "analysis", analysis)
    table.insert(1, "n", len(next(iter(res.values()))))
    return table


def main():
    """Decode, then test and save every requested control analysis."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis", nargs="+",
                    default=list(cfg.CONTROL_ANALYSES),
                    choices=list(cfg.CONTROL_ANALYSES))
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    jobs = [(a, p) for a in args.analysis for p in participants(a)]
    print(f"{len(jobs)} participant-analyses on {args.jobs} workers")
    Parallel(n_jobs=args.jobs)(delayed(run_one)(a, p, args.force)
                               for a, p in jobs)

    table = pd.concat([clusters(a) for a in cfg.CONTROL_ANALYSES],
                      ignore_index=True)
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string(index=False))
    out = cfg.OUTPUT / "stats" / "control_decoding_clusters.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
