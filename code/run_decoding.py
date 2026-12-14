#!/usr/bin/env python3
"""
Decode on-screen face side (left vs right) for every participant and condition.

Analyses (config.ANALYSES): "broadband" (Fig. 3b), the four frequency bands
"theta", "alpha", "beta", "gamma" (Fig. 3c-f) and the induced-only control
"induced_alpha", "induced_beta" (Supplemental Note 4). See
eegfaces/decoding.py for the procedure and eegfaces/config.py for every
parameter.

One result file per analysis and participant is written to
derivatives/decoding/<analysis>/<participant>.npz, holding the accuracy per
time point of each condition (balanced accuracy for broadband, AUC for the
bands), the classifier and the number of trials per side. A participant whose
file exists is skipped, so an interrupted run resumes where it stopped; pass
--force to recompute. Files are written under a temporary name and renamed, so
an interrupted run never leaves a partial result.

Runtime per participant: broadband about 6 CPU-minutes, each band about
1.5 minutes.

Run: python3 run_decoding.py [--analysis broadband alpha ...] [--jobs 8]
"""

import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import decoding as DEC


def out_path(analysis, participant, root=None):
    """Where the result of one analysis and participant is written."""
    root = cfg.OUTPUT if root is None else root
    return root / "decoding" / analysis / f"{participant}.npz"


def run_one(analysis, participant, force=False, root=None):
    """Decode one participant and write the result; return its path."""
    path = out_path(analysis, participant, root)
    if path.exists() and not force:
        return path
    t0 = time.time()
    epochs = D.read_epochs(participant)
    res = DEC.run_participant(analysis, participant, epochs)
    res["times"] = cfg.decoding_times(analysis)
    res["classifier"] = np.array(
        f"LinearSVC(C={cfg.SVM_C})" if analysis == "broadband" else "SVC()")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, path)
    print(f"  {analysis:13s} {participant}  {time.time() - t0:6.0f} s",
          flush=True)
    return path


def main():
    """Run the requested analyses for all (or the given) participants."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis", nargs="+", default=list(cfg.ANALYSES),
                    choices=cfg.ANALYSES)
    ap.add_argument("--participants", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--force", action="store_true",
                    help="recompute results that already exist")
    args = ap.parse_args()

    # every released participant is decoded; exclusions apply to group stats
    pids = args.participants or D.participant_ids(apply_exclusions=False)
    jobs = [(a, p) for a in args.analysis for p in pids]
    print(f"{len(jobs)} participant-analyses on {args.jobs} workers")
    Parallel(n_jobs=args.jobs, verbose=0)(
        delayed(run_one)(a, p, args.force) for a, p in jobs)


if __name__ == "__main__":
    main()
