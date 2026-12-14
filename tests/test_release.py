"""Checks of the released dataset and results.

These check that the dataset satisfies the assumptions the code makes, that it
carries no identifying information, and that the released results and
statistics are reproduced from the data. They read the released dataset
(cfg.DATA) and are skipped when it is absent.
"""

import mne
import numpy as np
import pandas as pd
import pytest

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import stats as S

pytestmark = [pytest.mark.release,
              pytest.mark.skipif(not (cfg.DATA / "participants.tsv").exists(),
                                 reason="released dataset not in data/")]

IDS = [f"sub-{k:02d}" for k in range(1, cfg.N_PARTICIPANTS + 1)]


def test_participants():
    """43 participants, sub-01 to sub-43; exclusions are released IDs."""
    assert D.participant_ids(apply_exclusions=False) == IDS
    assert cfg.EXCLUDE_PARTICIPANTS <= set(IDS)


@pytest.mark.parametrize("pid", IDS)
def test_epochs(pid):
    """63 EEG channels, stimulus-locked times, baseline -100 to 0 ms, only
    known event tags, and the trial table agrees with the epochs."""
    ep = mne.read_epochs(D.epochs_path(pid), preload=False, verbose="error")
    assert len(ep.ch_names) == cfg.N_CHANNELS
    assert set(ep.get_channel_types()) == {"eeg"}
    assert np.allclose(ep.times, cfg.TIMES)
    assert np.allclose(ep.baseline, (-0.1, 0.0), atol=1e-6)
    assert set(ep.event_id.items()) <= set(cfg.EVENT_ID.items())
    assert set(ep.events[:, 2]) <= set(cfg.EVENT_ID.values())
    trials = D.trials(pid)
    assert not any(c in trials.columns for c in ("participant", "date"))
    kept = trials[trials["kept"] == 1]
    assert len(kept) == len(ep)
    assert list(kept["trigger"]) == list(ep.events[:, 2])
    # every recorded face trial was epoched, and every trial type is present
    # (a few triggers, at most 10 per participant, were not recorded)
    assert 1558 <= len(trials) <= 1568
    assert set(trials["status"]) <= {"kept", "rejected"}
    assert trials.groupby("trigger").size().between(190, 196).all()
    assert set(ep.events[:, 2]) == set(cfg.EVENT_ID.values())


def check_presentation(trials):
    """Every scene appears twice, first before second, once as recorded and
    once mirrored, in different conditions; a scene whose other trigger was
    not recorded appears once."""
    assert set(trials["presentation"]) == {"first", "second"}
    assert trials["scene"].nunique() == cfg.N_SCENES
    n_once = 0
    for _, g in trials.groupby("scene"):
        if len(g) == 2:
            assert list(g["presentation"]) == ["first", "second"]
            assert g["image_version"].nunique() == 2
            assert g["condition"].nunique() == 2
        else:
            assert len(g) == 1
            n_once += 1
    assert n_once == 2 * cfg.N_SCENES - len(trials)


@pytest.mark.parametrize("pid", IDS)
def test_presentation_order(pid):
    """The scene and presentation columns of both trial tables."""
    target = D.trials(pid)
    preview = D.trials(pid, desc=cfg.PREVIEW_DESC)
    check_presentation(target)
    check_presentation(preview)
    cols = ["trial", "trigger", "scene", "presentation"]
    assert target[cols].equals(preview[cols])


@pytest.mark.parametrize("pid", IDS)
def test_preview_epochs(pid):
    """Preview-locked epochs: 63 EEG channels, -100 to 695 ms, baseline
    -100 to 0 ms, known event tags, agreeing with their trial table."""
    ep = mne.read_epochs(D.epochs_path(pid, desc=cfg.PREVIEW_DESC),
                         preload=False, verbose="error")
    assert len(ep.ch_names) == cfg.N_CHANNELS
    assert set(ep.get_channel_types()) == {"eeg"}
    assert np.allclose(ep.times, cfg.PREVIEW_TIMES)
    assert np.allclose(ep.baseline, (-0.1, 0.0), atol=1e-6)
    assert set(ep.event_id.items()) <= set(cfg.EVENT_ID.items())
    D.kept_trials(ep, D.trials(pid, desc=cfg.PREVIEW_DESC))
    if pid not in cfg.PREVIEW_EXCLUDE:
        assert set(ep.events[:, 2]) == set(cfg.EVENT_ID.values())


@pytest.mark.parametrize("desc", ["preproc", cfg.PREVIEW_DESC])
@pytest.mark.parametrize("pid", IDS)
def test_no_identifying_information(pid, desc):
    """No recording date, subject information, experimenter or annotations,
    and no laboratory code in the file."""
    path = D.epochs_path(pid, desc=desc)
    ep = mne.read_epochs(path, preload=False, verbose="error")
    info = ep.info
    assert info["meas_date"] is None or info["meas_date"].year <= 2000
    assert info["subject_info"] is None
    # mne's anonymize() writes this placeholder
    assert info["experimenter"] in (None, "mne_anonymize")
    assert ep.annotations is None or len(ep.annotations) == 0
    # Strings of the laboratory files and paths. Short strings such as a
    # year are not searched: they occur by chance in the binary voltages.
    raw = path.read_bytes()
    for needle in (b"c_eeg_G", b"_epochs.fif", b"/Users/", b"EEG_1",
                   b"cleaned_epoched_data", b"reepoched", b"cleaned_raw",
                   b"prevepochs", b"preview_epochs", b"psychopy"):
        assert needle not in raw


def released_or_skip(analysis):
    """The group decoding results, or skip if they are not released yet."""
    try:
        return D.decoding_results(analysis)
    except FileNotFoundError:
        pytest.skip(f"{analysis} results not available")


@pytest.mark.parametrize("analysis", cfg.ANALYSES)
def test_decoding_results(analysis):
    """Every participant has a result on the analysis' time axis, with
    accuracies between 0 and 1, made with the configured classifier."""
    prev, noprev = released_or_skip(analysis)
    times = cfg.decoding_times(analysis)
    assert prev.shape == noprev.shape == (len(D.participant_ids()),
                                          len(times))
    for x in (prev, noprev):
        assert ((x >= 0) & (x <= 1)).all()
    res = np.load(D.results_path(f"decoding/{analysis}", "sub-02.npz"))
    assert np.allclose(res["times"], times)
    expected = (f"LinearSVC(C={cfg.SVM_C})" if analysis == "broadband"
                else "SVC()")
    assert str(res["classifier"]) == expected


def test_released_cluster_table_is_reproduced():
    """The released decoding cluster table follows from the released
    results."""
    path = D.results_path("stats", "decoding_clusters.tsv")
    if not path.exists():
        pytest.skip("no released cluster table")
    released = pd.read_csv(path, sep="\t")
    for analysis in released["analysis"].unique():
        prev, noprev = D.decoding_results(analysis)
        fresh = S.decoding_clusters(prev, noprev,
                                    cfg.decoding_times(analysis))
        mine = released[released["analysis"] == analysis]
        assert list(fresh["start_ms"]) == list(mine["start_ms"])
        assert list(fresh["end_ms"]) == list(mine["end_ms"])
        assert np.allclose(fresh["p"], mine["p"])


BEH = cfg.BEHAVIOUR / "trials.tsv"


@pytest.mark.skipif(not BEH.exists(), reason="behavioural data not released")
def test_behaviour_trials():
    """24 participants x 784 trials, balanced design, no identifiers."""
    t = pd.read_csv(BEH, sep="\t", na_values="n/a")
    ids = [f"sub-{k:02d}" for k in range(1, 25)]
    assert sorted(t.participant_id.unique()) == ids
    assert (t.groupby("participant_id").size() == 784).all()
    assert (t.groupby(["participant_id", "condition"]).size() == 392).all()
    assert (t.groupby("participant_id").image_id.nunique() == 784).all()
    answered = t.response.notna()
    assert ((t.response == t.face_side)[answered]
            == t.correct[answered].astype(bool)).all()
    assert t.rt.dropna().gt(0).all()
    raw = b"".join(p.read_bytes() for p in cfg.BEHAVIOUR.iterdir())
    for needle in [b"/Users/", b"_noEt", b"Block8", b"Handedness"]:
        assert needle not in raw


@pytest.mark.skipif(not BEH.exists(), reason="behavioural data not released")
def test_behaviour_results():
    """The published behavioural results (RT: 451 vs 477 ms; accuracy
    98.54 vs 98.17 %, t(23) = 2.92)."""
    import run_behaviour as B
    t = B.load()
    rt = B.per_participant(t, "rt") * 1000
    acc = B.per_participant(t, "correct") * 100
    r = B.paired(rt["preview"], rt["no_preview"])
    assert round(r["mean_a"]) == 451 and round(r["mean_b"]) == 477
    assert r["t"] == pytest.approx(-5.48, abs=.01)
    r = B.paired(acc["preview"], acc["no_preview"])
    assert (round(r["mean_a"], 2), round(r["mean_b"], 2)) == (98.54, 98.17)
    assert r["t"] == pytest.approx(2.92, abs=.01)


@pytest.mark.parametrize("analysis", list(cfg.CONTROL_ANALYSES))
def test_control_results(analysis):
    """The Supplemental Note 1-2 results are complete, on the analysis' time
    axis, and their released cluster table is reproduced."""
    import run_control_decoding as RC
    released = cfg.DERIVATIVES / "stats" / "control_decoding_clusters.tsv"
    if not released.exists():
        pytest.skip("control decoding results not released yet")
    res = RC.results(analysis)
    times = cfg.decoding_times(analysis)
    for x in res.values():
        assert x.shape == (len(RC.participants(analysis)), len(times))
        assert ((x >= 0) & (x <= 1)).all()
    table = pd.read_csv(released, sep="\t")
    table = table[table["analysis"] == analysis].reset_index(drop=True)
    new = RC.clusters(analysis)
    assert len(new) == len(table)
    assert np.allclose(new[["start_ms", "end_ms"]], table[["start_ms",
                                                           "end_ms"]])
