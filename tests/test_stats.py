"""Unit tests of the group statistics, on synthetic data."""

import numpy as np
from scipy import stats

from eegfaces import stats as S


def test_dz():
    """dz is the mean over the SD with ddof = 1."""
    x = np.array([1.0, 2.0, 4.0])
    assert np.isclose(S.dz(x), x.mean() / x.std(ddof=1))


def test_cluster_threshold():
    """One-sided and two-sided thresholds at p < .05."""
    assert np.isclose(S.cluster_threshold(43, 1), stats.t.ppf(.95, 42))
    assert np.isclose(S.cluster_threshold(43, 0), stats.t.ppf(.975, 42))


def test_cluster_table_finds_an_injected_effect():
    """An effect from 40 to 59 is found as one positive cluster there."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((30, 100))
    x[:, 40:60] += 1.0
    times = np.arange(100) / 1000
    tab = S.cluster_table(x, times, 1, "test", n_permutations=500)
    assert len(tab) == 1
    row = tab.iloc[0]
    assert 35 <= row.start_ms <= 41 and 58 <= row.end_ms <= 64
    assert row.p < .01 and row.direction == "positive"


def test_cluster_test_is_reproducible():
    """A fixed seed gives identical p-values."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((20, 50)) + 0.3
    a = S.cluster_test(x, 0, n_permutations=200)
    b = S.cluster_test(x, 0, n_permutations=200)
    assert [p for _, p in a] == [p for _, p in b]


def test_two_sided_finds_negative_effects():
    """tail = 0 reports a negative cluster with direction negative."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((30, 80))
    x[:, 20:40] -= 1.0
    tab = S.cluster_table(x, np.arange(80) / 1000, 0, "diff",
                          n_permutations=500)
    assert len(tab) == 1 and tab.iloc[0].direction == "negative"


def test_peaks():
    """The highest value inside the window and its time."""
    x = np.array([[0, 5, 1, 9], [3, 1, 2, 0]], float)
    t = np.array([0.0, 0.1, 0.2, 0.3])
    amp, lat = S.peaks(x, t, (0.0, 0.2))
    assert list(amp) == [5, 3] and list(lat) == [0.1, 0.0]
