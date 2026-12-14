"""The behavioural analysis: the 2 x 2 ANOVA shortcut and the paired test."""

import numpy as np
import pandas as pd
import pytest

import run_behaviour as B


def anova_by_sums_of_squares(y):
    """Classic repeated-measures ANOVA on y (subjects x 2 x 2)."""
    n = y.shape[0]
    g = y.mean()
    a = y.mean(axis=(0, 2))
    b = y.mean(axis=(0, 1))
    s = y.mean(axis=(1, 2))
    sa = y.mean(axis=2)
    sb = y.mean(axis=1)
    ab = y.mean(axis=0)
    ss_a = 2 * n * ((a - g) ** 2).sum()
    ss_as = 2 * ((sa - a[None] - s[:, None] + g) ** 2).sum()
    ss_b = 2 * n * ((b - g) ** 2).sum()
    ss_bs = 2 * ((sb - b[None] - s[:, None] + g) ** 2).sum()
    inter = ab - a[:, None] - b[None] + g
    ss_ab = n * (inter ** 2).sum()
    res = (y - sa[:, :, None] - sb[:, None, :] - ab[None] + a[None, :, None]
           + b[None, None, :] + s[:, None, None] - g)
    ss_abs = (res ** 2).sum()
    df = n - 1
    return [ss_a / (ss_as / df), ss_b / (ss_bs / df), ss_ab / (ss_abs / df)]


def test_anova_matches_sums_of_squares():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(24, 2, 2)) + np.array([[0, .3], [.5, .4]])
    cols = pd.MultiIndex.from_product([["preview", "no_preview"],
                                       ["original", "mirrored"]])
    m = pd.DataFrame(y.reshape(24, 4), columns=cols)
    got = B.anova_2x2(m).F.values
    assert np.allclose(got, anova_by_sums_of_squares(y))


def test_paired_effect_sizes():
    a = pd.Series([1., 2., 3., 4.])
    b = pd.Series([0., 2., 2., 2.])
    r = B.paired(a, b)
    d = a - b
    assert r["dz"] == pytest.approx(d.mean() / d.std(ddof=1))
    assert r["d_av"] == pytest.approx(
        d.mean() / np.sqrt((a.var() + b.var()) / 2))
    assert r["df"] == 3
