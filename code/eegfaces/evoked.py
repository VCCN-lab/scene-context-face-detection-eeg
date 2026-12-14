"""
Evoked-response measures (Supplemental Note 3).

Global field power (GFP) is the spatial standard deviation of the
condition-averaged voltage across all 63 electrodes at each time point. The
face-location-specific response is contralateral minus ipsilateral activity
over posterior electrodes, relative to the side on which the face appeared.
"""

import numpy as np

from . import config as cfg


def gfp(epochs, condition):
    """(n_times,) GFP of the average of all trials of `condition`."""
    return epochs[condition].average().data.std(axis=0)


def lateralization(epochs, condition):
    """(n_times,) contralateral minus ipsilateral voltage over the posterior
    clusters, averaged over the two face sides weighted by their trial
    counts."""
    left = epochs[f"{condition}/left"]
    right = epochs[f"{condition}/right"]
    ev_l, ev_r = left.average(), right.average()

    def mean(ev, chans):
        return ev.copy().pick(list(chans)).data.mean(axis=0)

    # a face on the left is contralateral to the right hemisphere
    diff_l = (mean(ev_l, cfg.RIGHT_POSTERIOR)
              - mean(ev_l, cfg.LEFT_POSTERIOR))
    diff_r = (mean(ev_r, cfg.LEFT_POSTERIOR)
              - mean(ev_r, cfg.RIGHT_POSTERIOR))
    n_l, n_r = len(left), len(right)
    return (n_l * diff_l + n_r * diff_r) / (n_l + n_r)


def participant_measures(epochs):
    """GFP and lateralization of both conditions, keyed e.g.
    "gfp_preview"."""
    out = {}
    for cond in cfg.CONDITIONS:
        out[f"gfp_{cond}"] = gfp(epochs, cond)
        out[f"lat_{cond}"] = lateralization(epochs, cond)
    return out


def rejection_rate(trials):
    """Percentage of epoched face trials rejected by the amplitude criterion,
    per condition, from a participant's trial table (data.trials). Trials
    that were never epoched are not counted."""
    out = {}
    for c in cfg.CONDITIONS:
        status = trials.loc[trials["condition"] == c, "status"]
        status = status[status != "not_epoched"]
        out[c] = 100 * float(np.mean(status == "rejected"))
    return out


def stack(dicts, key):
    """Stack one key of a list of per-participant dicts into an array."""
    return np.stack([d[key] for d in dicts])
