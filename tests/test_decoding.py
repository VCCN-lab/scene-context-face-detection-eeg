"""Unit tests of the decoding procedure, on synthetic data."""

import numpy as np
import pytest

from eegfaces import config as cfg
from eegfaces import decoding as DEC


def test_remove_evoked_is_leave_one_out():
    """Each trial loses the mean of the other trials of its class: a
    response common to all trials of a class is removed exactly, and the
    trial itself does not enter the mean subtracted from it."""
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], [6, 9])
    erp = rng.normal(size=(2, 3, 20))
    noise = rng.normal(size=(len(y), 3, 20))
    x = erp[y] + noise
    out = DEC.remove_evoked(x, y)
    for i in range(len(y)):
        others = [j for j in np.flatnonzero(y == y[i]) if j != i]
        assert np.allclose(out[i], x[i] - x[others].mean(axis=0))
    # no class mean remains: the residuals are the noise minus a
    # leave-one-out noise mean, the same for both classes
    clean = DEC.remove_evoked(erp[y], y)
    assert np.allclose(clean, 0)


def test_windows_and_their_times():
    """Window w spans samples w .. w + WINDOW - 1 and is labelled by the
    time of its centre."""
    x = np.arange(20, dtype=float)[None, None, :] * np.ones((3, 2, 1))
    w = DEC.windows(x, n=4)
    assert w.shape == (17, 3, 2 * 4)
    assert np.allclose(w[5, 0, :4], [5, 6, 7, 8])          # channel 0
    n_win = cfg.N_TIMES - cfg.WINDOW + 1
    assert len(cfg.BROADBAND_TIMES) == n_win
    centre = cfg.TIMES[:n_win] + (cfg.WINDOW - 1) / 2 / cfg.SFREQ
    assert np.allclose(cfg.BROADBAND_TIMES, centre)
    assert np.isclose(cfg.BROADBAND_TIMES[0], -0.0775)
    assert cfg.decoding_times("alpha") is cfg.TIMES


def test_balanced_accuracy():
    y = np.array([0, 0, 0, 1])
    assert DEC.balanced_accuracy(y, np.array([0, 0, 0, 0])) == 0.5
    assert DEC.balanced_accuracy(y, np.array([0, 0, 1, 1])) == \
        pytest.approx((2 / 3 + 1) / 2)


def test_single_trial_folds_are_stratified():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], [95, 105])
    folds = DEC.single_trial_folds(y, rng)
    assert len(folds) == cfg.N_FOLDS
    for _, test in folds:
        assert abs(y[test].mean() - y.mean()) < 0.06


def test_null_accuracy_is_at_chance():
    """On pure noise the balanced accuracy averages 0.5."""
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1], 60)
    acc = [DEC.decode_broadband(rng.standard_normal((120, 6, 12)), y, rng)
           for _ in range(40)]
    assert abs(np.mean(acc) - 0.5) < 0.02


def test_signal_is_decoded_where_it_is():
    """A class difference confined to some samples is decoded in the windows
    that contain them and not in windows far away."""
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1], 80)
    x = rng.standard_normal((160, 6, 60))
    x[y == 1, :, 40:45] += 1.0
    acc = DEC.decode_broadband(x, y, rng)
    assert acc[36:40].mean() > 0.9           # windows covering 40-44
    assert abs(acc[:20].mean() - 0.5) < 0.06


def test_rng_is_reproducible_and_distinct():
    """The same analysis, participant and condition give the same random
    stream; another condition gives a different one."""
    a = DEC.rng_for("broadband", "sub-02", "preview").random(3)
    b = DEC.rng_for("broadband", "sub-02", "preview").random(3)
    c = DEC.rng_for("broadband", "sub-02", "no_preview").random(3)
    assert np.allclose(a, b) and not np.allclose(a, c)


def test_decoding_is_reproducible():
    x = np.random.default_rng(4).standard_normal((40, 3, 15))
    y = np.repeat([0, 1], 20)
    a = DEC.decode_broadband(x, y, np.random.default_rng(1))
    b = DEC.decode_broadband(x, y, np.random.default_rng(1))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("band,other", [("alpha", "beta"), ("beta", "alpha")])
def test_band_power_selects_the_band(band, other):
    """A sinusoid in one band carries more power in that band."""
    t = cfg.TIMES
    f = {"alpha": 10.0, "beta": 20.0}[band]
    x = np.sin(2 * np.pi * f * t)[None, None, :] * np.ones((2, 1, 1))
    mid = slice(80, 160)
    assert (DEC.band_power(x, band)[..., mid].mean()
            > 5 * DEC.band_power(x, other)[..., mid].mean())


def test_band_auc_matches_cross_val_score():
    """band_auc equals scikit-learn's pipeline: StandardScaler on all trials,
    SVC(), unshuffled StratifiedKFold(10), roc_auc."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1], 40)
    x = rng.normal(size=(2, 80, 5))
    x[:, y == 1, 0] += 0.8
    auc = DEC.band_auc(x, y, DEC.unshuffled_folds(y))
    for t in range(2):
        ref = cross_val_score(SVC(), StandardScaler().fit_transform(x[t]), y,
                              cv=StratifiedKFold(10), scoring="roc_auc")
        assert np.isclose(auc[t], ref.mean())
