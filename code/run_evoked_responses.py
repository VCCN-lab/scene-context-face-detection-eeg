#!/usr/bin/env python3
"""
Evoked responses and trial rejection (Methods; Supplemental Note 3).

* Trial rejection: the percentage of face trials rejected by the 300 uV
  criterion in each condition, compared with a paired t-test.
* Global field power (GFP) of the target-evoked response, preview versus no
  preview, cluster-based sign-permutation test across the whole epoch.
* Contralateral minus ipsilateral posterior activity, preview versus no preview
  and each condition against zero, with the same test.

Per-participant waveforms are written to derivatives/evoked/evoked_measures.npz
(recomputed only with --force), the clusters to
derivatives/stats/evoked_clusters.tsv and the rejection rates to
derivatives/stats/trial_rejection.tsv.

Run: python3 run_evoked_responses.py [--force]
"""

import argparse

import numpy as np
import pandas as pd

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import evoked as EV
from eegfaces import stats as S

CACHE = "evoked_measures.npz"


def measures(force=False):
    """Per-participant GFP and lateralization of every released participant,
    cached; returns (ids, dict of arrays)."""
    path = cfg.OUTPUT / "evoked" / CACHE
    released = D.results_path("evoked", CACHE)
    if not force and released.exists():
        r = np.load(released)
        return list(r["participants"]), {k: r[k] for k in r.files
                                         if k != "participants"}
    ids = D.participant_ids(apply_exclusions=False)
    per = [EV.participant_measures(D.read_epochs(p)) for p in ids]
    out = {k: EV.stack(per, k) for k in per[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, participants=np.array(ids), **out)
    return ids, out


def main():
    """Print and save the rejection rates and the evoked-response tests."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = cfg.OUTPUT / "stats"
    out.mkdir(parents=True, exist_ok=True)
    keep = D.participant_ids()
    print(f"N = {len(keep)} (excluded: "
          f"{', '.join(sorted(cfg.EXCLUDE_PARTICIPANTS)) or 'none'})\n")

    # ---------------------------------------------------- trial rejection
    rates = pd.DataFrame([dict(participant_id=p, **EV.rejection_rate(
        D.trials(p))) for p in keep])
    r = S.paired(rates["preview"], rates["no_preview"])
    print("trial rejection (% of face trials)")
    print(f"  preview    {r['mean_a']:.2f} +/- {r['sd_a']:.2f}")
    print(f"  no preview {r['mean_b']:.2f} +/- {r['sd_b']:.2f}")
    print(f"  t({r['df']}) = {r['t']:.2f}, p = {r['p']:.3f}\n")
    rates.to_csv(out / "trial_rejection.tsv", sep="\t", index=False,
                 float_format="%.4f")

    # ------------------------------------------------------ GFP and lat
    ids, m = measures(args.force)
    sel = np.isin(ids, keep)
    t = cfg.TIMES
    tests = [
        ("gfp", "preview - no_preview", 0,
         m["gfp_preview"][sel] - m["gfp_no_preview"][sel]),
        ("lateralization", "preview - no_preview", 0,
         m["lat_preview"][sel] - m["lat_no_preview"][sel]),
        ("lateralization", "preview vs 0", 0, m["lat_preview"][sel]),
        ("lateralization", "no_preview vs 0", 0, m["lat_no_preview"][sel]),
    ]
    tables = []
    for measure, label, tail, x in tests:
        # scaled to microvolts so the printed differences are readable
        tab = S.cluster_table(x * 1e6, t, tail, label)
        tab.insert(0, "measure", measure)
        tables.append(tab)
        print(f"{measure}: {label}")
        for row in tab.itertuples():
            print(f"  {row.start_ms:6.0f} - {row.end_ms:6.0f} ms  "
                  f"p = {row.p:.4f}  cluster dz = {row.cluster_dz:+.2f}  "
                  f"{row.direction}")
        if tab.empty:
            print("  no significant clusters")
    pd.concat(tables, ignore_index=True).to_csv(
        out / "evoked_clusters.tsv", sep="\t", index=False,
        float_format="%.6g")


if __name__ == "__main__":
    main()
