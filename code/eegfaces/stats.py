"""
Group-level inference.

All time courses are tested with sign-permutation tests and cluster-based
correction across time (mne.stats.permutation_cluster_1samp_test). Each
participant contributes one value per time point; under the null hypothesis the
sign of that value (accuracy minus chance, or the difference between
conditions) is exchangeable, so the null distribution is built by flipping the
signs of whole participants. Clusters are runs of adjacent time points whose t
exceeds the cluster-forming threshold; their mass is the sum of t.
"""

import inspect

import numpy as np
import pandas as pd
from mne.stats import permutation_cluster_1samp_test
from scipy import stats

from . import config as cfg


def dz(x, axis=0):
    """Cohen's dz: mean / SD (ddof = 1) along `axis`."""
    x = np.asarray(x, float)
    return x.mean(axis) / x.std(axis, ddof=1)


def cluster_threshold(n, tail, alpha=cfg.CLUSTER_ALPHA):
    """t threshold forming clusters: one-sided or two-sided p < alpha."""
    q = 1 - alpha if tail != 0 else 1 - alpha / 2
    return stats.t.ppf(q, n - 1)


def cluster_test(x, tail, n_permutations=cfg.N_PERMUTATIONS,
                 seed=cfg.STATS_SEED):
    """Cluster-corrected sign-permutation test of `x` (participants x time)
    against zero. tail = 1 tests x > 0, tail = 0 is two-sided.

    Returns a list of (indices, p) for every cluster, in time order."""
    x = np.asarray(x, float)
    thr = cluster_threshold(len(x), tail)   # MNE uses +/- thr when tail = 0
    # MNE 1.13 renamed `seed` to `rng`, and an integer means a different
    # random generator under each name: np.random.default_rng(seed) for
    # `rng`, the legacy np.random.RandomState(seed) for `seed`. Passing a
    # Generator gives the same permutations under either name, i.e. on
    # every supported MNE version (the released statistics use it).
    params = inspect.signature(permutation_cluster_1samp_test).parameters
    random = {"rng" if "rng" in params else "seed":
              np.random.default_rng(seed)}
    _, clusters, p, _ = permutation_cluster_1samp_test(
        x, threshold=thr, n_permutations=n_permutations, tail=tail,
        out_type="indices", verbose="error", **random)
    out = [(np.asarray(c[0]), float(pv)) for c, pv in zip(clusters, p)]
    return sorted(out, key=lambda c: c[0][0])


def cluster_table(x, times, tail, label, alpha=cfg.ALPHA, **kw):
    """Significant clusters of `x` as a table: start and end (ms), p, the
    largest |dz| in the cluster with its time, the dz of the cluster average,
    and the sign of the effect."""
    rows = []
    d = dz(x)
    for idx, p in cluster_test(x, tail, **kw):
        if p > alpha:
            continue
        peak = idx[np.argmax(np.abs(d[idx]))]
        avg = np.asarray(x)[:, idx].mean(axis=1)
        rows.append(dict(
            test=label,
            start_ms=round(times[idx[0]] * 1000, 1),
            end_ms=round(times[idx[-1]] * 1000, 1),
            p=p,
            max_abs_dz=abs(d[peak]),
            max_dz_ms=round(times[peak] * 1000, 1),
            cluster_dz=dz(avg),
            direction="positive" if avg.mean() > 0 else "negative"))
    cols = ["test", "start_ms", "end_ms", "p", "max_abs_dz", "max_dz_ms",
            "cluster_dz", "direction"]
    return pd.DataFrame(rows, columns=cols)


def decoding_clusters(prev, noprev, times, **kw):
    """All tests of one decoding analysis: each condition against chance
    (one-sided) and preview minus no preview (two-sided)."""
    return pd.concat([
        cluster_table(prev - cfg.CHANCE, times, 1, "preview > chance", **kw),
        cluster_table(noprev - cfg.CHANCE, times, 1,
                      "no_preview > chance", **kw),
        cluster_table(prev - noprev, times, 0, "preview - no_preview", **kw),
    ], ignore_index=True)


def paired(a, b):
    """Paired t-test of a against b, with dz of the difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_rel(a, b)
    return dict(mean_a=a.mean(), sd_a=a.std(ddof=1), mean_b=b.mean(),
                sd_b=b.std(ddof=1), t=t, df=len(a) - 1, p=p, dz=dz(a - b))


def window_mask(times, window):
    """Boolean mask of `times` (s) inside the closed interval `window`."""
    return (times >= window[0]) & (times <= window[1])


def peaks(x, times, window):
    """Each participant's highest value inside `window` and its time (s)."""
    m = window_mask(times, window)
    i = np.argmax(x[:, m], axis=1)
    return x[:, m][np.arange(len(x)), i], times[m][i]
