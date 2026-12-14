"""Tests of how export_data.py matches epochs to their triggers, on
synthetic epochs."""

import mne
import numpy as np
import pandas as pd
import pytest

import export_data as X
from eegfaces import config as cfg


def make_epochs(descriptions, epoched, codes, sfreq=100.0):
    """Epochs created the way the laboratory files were: events from every
    annotation that does not start with BAD or EDGE, epochs from those whose
    trigger is in `epoched`, with the event codes in `codes`
    (trigger -> code)."""
    n = len(descriptions)
    info = mne.create_info(["Cz", "photo"], sfreq, ["eeg", "misc"])
    raw = mne.io.RawArray(np.zeros((2, int(sfreq * (2 * n + 4)))), info,
                          verbose="error")
    raw.set_annotations(mne.Annotations(np.arange(n) * 2.0 + 1, 0,
                                        descriptions))
    events = []
    for k, d in enumerate(descriptions):
        if d.startswith(("BAD", "EDGE")):
            continue
        t = X.trigger(d)
        events.append([int((k * 2 + 1) * sfreq), 0, codes.get(t, 900 + k)])
    events = np.array(events)
    wanted = {f"c{codes[t]}": codes[t] for t in epoched}
    return mne.Epochs(raw, events, wanted, tmin=0, tmax=0.5, baseline=None,
                      preload=True, on_missing="ignore", verbose="error")


@pytest.mark.parametrize("text,code", [("Stimulus/S 11", 11),
                                       ("Stimulus/S  3", 3),
                                       ("Stimulus/S144", 144),
                                       ("New Segment/", None),
                                       ("BAD boundary", None)])
def test_trigger(text, code):
    """Trigger numbers are read from the annotation text."""
    assert X.trigger(text) == code


def test_triggers_with_segments_and_boundaries():
    """New Segment markers count as events, boundaries do not."""
    desc = ["New Segment/", "Stimulus/S 11", "BAD boundary", "Stimulus/S 51",
            "Stimulus/S 22", "EDGE boundary", "Stimulus/S 41"]
    ep = make_epochs(desc, [11, 22, 41], {11: 11, 22: 22, 41: 41, 51: 51})
    kept, all_trig = X.triggers_of_epochs(ep)
    assert list(kept) == [11, 22, 41]
    assert list(all_trig) == [-1, 11, 51, 22, 41]
    assert X.check_codes(ep.events[:, 2], kept)


def test_offset_codes_are_detected():
    """Codes numbered differently from the triggers are re-derived."""
    desc = ["Stimulus/S 11", "Stimulus/S 12", "Stimulus/S 21"]
    ep = make_epochs(desc, [12, 21], {11: 2, 12: 3, 21: 4})
    kept, _ = X.triggers_of_epochs(ep)
    assert list(kept) == [12, 21]
    assert not X.check_codes(ep.events[:, 2], kept)


def test_trial_table_statuses():
    """Kept, rejected and never-epoched face trials; non-face events are
    not listed."""
    desc = ["Stimulus/S 11", "Stimulus/S 51", "Stimulus/S 12", "Stimulus/S 21"]
    ep = make_epochs(desc, [11, 12], {11: 11, 12: 12, 21: 21, 51: 51})
    ep.drop([1], reason="Cz")
    _, all_trig = X.triggers_of_epochs(ep)
    tab = X.trial_table(ep, all_trig)
    assert list(tab["trigger"]) == [11, 12, 21]
    assert list(tab["status"]) == ["kept", "rejected", "not_epoched"]
    assert list(tab["kept"]) == [1, 0, 0]
    assert tab.loc[1, "rejected_channels"] == "Cz"


def test_event_tags_name_the_onscreen_side():
    """Mirroring moves the face to the other side of the screen."""
    # trigger 31: face on the left of the image, mirrored
    assert cfg.EVENT_ID["preview/mirrored/right"] == 31
    # trigger 41: face on the right of the image, mirrored
    assert cfg.EVENT_ID["preview/mirrored/left"] == 41
    sides = {name.split("/")[2] for name in cfg.EVENT_ID}
    assert sides == set(cfg.SIDES)


def test_presentation_from_log(tmp_path):
    """Triggers and scenes are read from the PsychoPy log, foils skipped, and
    the log aligned with a recorded sequence that misses a trigger."""
    import export_presentation as EP
    log = tmp_path / "G0007_XX0101_Face_Detection_EEG_1_0101.log"
    lines = []
    for prev, targ in [
            ("Part_1/5_l_f_no.png", "Part_1/5_l_f_with.png"),            # 11
            ("Part_1/graypreview.png", "Part_1/9_r_m_mirrored_with.png"),  # 42
            ("Part_1/Places365_val_1.png", "Part_1/Places365_val_1.png"),
            ("Part_1/graypreview.png", "Part_1/5_l_f_mirrored_with.png"),  # 32
            ("Part_1/9_r_m_no.png", "Part_1/9_r_m_with.png")]:             # 21
        lines += [f"1.0 \tEXP \tprev_2: image = '{prev}'",
                  f"1.0 \tEXP \ttarget_2: image = '{targ}'"]
    log.write_text("\n".join(lines))
    rows = EP.log_trials(log)
    assert rows == [(11, 5), (42, 9), (32, 5), (21, 9)]
    assert EP.presentation_order(rows) == ["first", "first", "second",
                                           "second"]
    table = pd.DataFrame({"trigger": [11, 32, 21]})       # 42 not recorded
    out, missing = EP.annotate(table, rows)
    assert missing == 1
    assert list(out["scene"]) == [5, 5, 9]
    assert list(out["presentation"]) == ["first", "second", "second"]
    with pytest.raises(ValueError):
        EP.align([11, 21], [11, 22])
