"""Where the code reads the released dataset and writes its results, and how
it selects conditions from the epochs."""

import mne
import numpy as np
import pytest

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import evoked as EV


@pytest.fixture
def output(tmp_path, monkeypatch):
    """Point cfg.OUTPUT at a fresh folder under `tmp_path` and return it."""
    out = tmp_path / "derivatives"
    monkeypatch.setattr(cfg, "OUTPUT", out)
    return out


def test_data_root_defaults_to_repository_data():
    """Without EEGFACES_DATA the data root is the repository's data/."""
    assert cfg.data_root({}) == cfg.ROOT / "data"


def test_data_root_follows_environment(tmp_path):
    """EEGFACES_DATA sets the data root."""
    env = {"EEGFACES_DATA": str(tmp_path / "elsewhere")}
    assert cfg.data_root(env) == tmp_path / "elsewhere"


def test_results_path_prefers_fresh_result(output):
    """A fresh result in cfg.OUTPUT is read before the released one."""
    released = D.results_path("decoding/broadband", "sub-02.npz")
    assert released == cfg.DERIVATIVES / "decoding/broadband/sub-02.npz"
    fresh = output / "decoding/broadband/sub-02.npz"
    fresh.parent.mkdir(parents=True)
    fresh.write_bytes(b"")
    assert D.results_path("decoding/broadband", "sub-02.npz") == fresh


def tagged_epochs():
    """Synthetic epochs with one trial of every event tag; the voltage of a
    trial equals its trigger code."""
    codes = np.array(sorted(cfg.EVENT_ID.values()))
    info = mne.create_info(list(cfg.LEFT_POSTERIOR + cfg.RIGHT_POSTERIOR),
                           100.0, "eeg")
    data = codes[:, None, None] * np.ones((len(codes), 6, 5))
    events = np.c_[np.arange(len(codes)) * 10, np.zeros(len(codes), int),
                   codes]
    return mne.EpochsArray(data, info, events, event_id=cfg.EVENT_ID,
                           verbose="error")


def test_condition_data_selects_by_tag():
    """Each condition holds its own four trial types; side follows the
    screen (mirrored trials included)."""
    x, y = D.condition_data(tagged_epochs(), "preview")
    got = sorted(zip(x[:, 0, 0].astype(int), y))
    assert got == [(11, 0), (21, 1), (31, 1), (41, 0)]
    x, y = D.condition_data(tagged_epochs(), "no_preview")
    assert sorted(x[:, 0, 0].astype(int)) == [12, 22, 32, 42]


def test_rejection_rate_ignores_never_epoched_trials():
    """Never-epoched trials are neither kept nor rejected."""
    import pandas as pd
    t = pd.DataFrame({"condition": ["preview"] * 4 + ["no_preview"] * 2,
                      "status": ["kept", "rejected", "not_epoched",
                                 "not_epoched", "kept", "kept"]})
    r = EV.rejection_rate(t)
    assert r["preview"] == 50 and r["no_preview"] == 0
