#!/usr/bin/env python3
"""
Group statistics of every decoding analysis (Fig. 3b-f, Supplemental Note 4).

For each analysis: preview and no-preview accuracy against chance (one-sided)
and the preview minus no-preview difference (two-sided), each with
cluster-based sign-permutation tests across time (config.N_PERMUTATIONS).
Broadband times are window centres, band-power times are samples
(config.decoding_times).

Writes derivatives/stats/decoding_clusters.tsv (one row per significant
cluster) and prints it, with the onset of above-chance decoding.

Run: python3 run_decoding_statistics.py [--analysis broadband alpha ...]
"""

import argparse

import pandas as pd

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import stats as S


def analyse(analysis):
    """Cluster table of one analysis."""
    prev, noprev = D.decoding_results(analysis)
    times = cfg.decoding_times(analysis)
    table = S.decoding_clusters(prev, noprev, times)
    table.insert(0, "analysis", analysis)
    table.insert(1, "n", len(prev))
    return table


def main():
    """Analyse, print and save every requested analysis."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis", nargs="+", default=list(cfg.ANALYSES),
                    choices=cfg.ANALYSES)
    args = ap.parse_args()

    tables = []
    for a in args.analysis:
        t = analyse(a)
        tables.append(t)
        axis = "window centres" if a == "broadband" else "samples"
        print(f"\n{a}  (N = {t['n'].iloc[0] if len(t) else '?'}; "
              f"times are {axis}, ms)")
        if t.empty:
            print("  no significant clusters")
        for r in t.itertuples():
            print(f"  {r.test:22s} {r.start_ms:7.1f} - {r.end_ms:7.1f} ms  "
                  f"p = {r.p:.4f}  max |dz| = {r.max_abs_dz:.2f} "
                  f"(at {r.max_dz_ms:.0f} ms)  cluster dz = "
                  f"{r.cluster_dz:+.2f}  {r.direction}")
    out = cfg.OUTPUT / "stats"
    out.mkdir(parents=True, exist_ok=True)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(out / "decoding_clusters.tsv", sep="\t", index=False,
                  float_format="%.6g")
    print(f"\nwrote {out / 'decoding_clusters.tsv'}")


if __name__ == "__main__":
    main()
