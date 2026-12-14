#!/usr/bin/env python3
"""
Early and late decoding peaks (Supplemental Note 6).

For every participant and condition, the highest broadband decoding accuracy
inside an early and a late window (config.PEAK_WINDOWS, window-centre times)
and its latency. Peak accuracy and latency are compared between conditions with
paired t-tests; the two amplitude tests are Bonferroni corrected.

Writes derivatives/stats/peaks.tsv.

Run: python3 run_peak_analysis.py
"""

import pandas as pd

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import stats as S


def main():
    """Print and save the peak comparisons."""
    prev, noprev = D.decoding_results("broadband")
    t = cfg.BROADBAND_TIMES
    n_amp = len(cfg.PEAK_WINDOWS)
    rows = []
    print(f"N = {len(prev)}; Bonferroni-corrected alpha for the {n_amp} "
          f"amplitude tests = {cfg.ALPHA / n_amp:.4f}\n")
    for name, window in cfg.PEAK_WINDOWS.items():
        amp_p, lat_p = S.peaks(prev, t, window)
        amp_n, lat_n = S.peaks(noprev, t, window)
        for measure, a, b, scale in [("accuracy", amp_p, amp_n, 1),
                                     ("latency_ms", lat_p, lat_n, 1000)]:
            r = S.paired(a * scale, b * scale)
            p_corr = min(r["p"] * n_amp, 1) if measure == "accuracy" else None
            rows.append(dict(window=name,
                             window_ms=f"{window[0] * 1000:.0f}-"
                                       f"{window[1] * 1000:.0f}",
                             measure=measure, preview=r["mean_a"],
                             preview_sd=r["sd_a"], no_preview=r["mean_b"],
                             no_preview_sd=r["sd_b"], t=r["t"], df=r["df"],
                             p=r["p"], p_bonferroni=p_corr, dz=r["dz"]))
            corr = "" if p_corr is None else f", Bonferroni p = {p_corr:.4f}"
            print(f"{name:5s} peak {measure:10s} preview {r['mean_a']:8.3f} "
                  f"vs no preview {r['mean_b']:8.3f}: t({r['df']}) = "
                  f"{r['t']:+.2f}, p = {r['p']:.4f}{corr}, dz = "
                  f"{r['dz']:+.2f}")
    out = cfg.OUTPUT / "stats"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "peaks.tsv", sep="\t", index=False,
                              float_format="%.6g", na_rep="n/a")


if __name__ == "__main__":
    main()
