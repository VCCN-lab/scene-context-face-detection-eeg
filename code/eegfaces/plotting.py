"""
Shared figure style.

Decoding time courses are drawn as in the published figures: group mean +/- SEM
per condition (red = preview, yellow = no preview), chance as a dashed line,
coloured bars below the curves for clusters above chance and a black bar above
them for clusters where the conditions differ. Times are window centres.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as cfg

FONT = 28
TICK_FONT = FONT * .85                  # axis tick labels
LEGEND_FONT = FONT * .9                 # legend entries

# The journal does not allow panel titles in figure files; the captions say
# which analysis each panel shows. Set to True for titled panels.
SHOW_TITLES = False


def use_style(dpi=300):
    """Set the figure resolution, tight bounding boxes and embedded fonts."""
    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def clean(ax):
    """Hide the top and right spines of `ax` and return it."""
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return ax


def condition_colours():
    """Plot colour of each condition, keyed by condition name."""
    return {"preview": cfg.C_PREVIEW, "no_preview": cfg.C_NO_PREVIEW,
            "first": cfg.C_FIRST, "second": cfg.C_SECOND}


def sem(x):
    """Standard error of the mean across participants (axis 0)."""
    return x.std(axis=0, ddof=1) / np.sqrt(len(x))


def timecourse(ax, times, curves, clusters, chance=None, ylabel="",
               scale=1.0, yrange=None, diff_below=False):
    """Mean +/- SEM of each condition with the cluster bars.

    `curves` maps condition -> (participants x time); `clusters` is a cluster
    table (stats.cluster_table / decoding_clusters) with columns test,
    start_ms and end_ms. `yrange` (low, high), in plotted units, fixes the
    data range that the cluster bars and the y-axis are laid out around, so
    that several panels share one scale (the axis ends at `high`); by default
    the panel's own range is used. With `diff_below` the bar of the condition
    difference is drawn below the curves, above the two bars against chance,
    instead of above the curves. Returns the plotted source data."""
    t = times * 1000
    src = {"time_ms": t}
    top, bottom = -np.inf, np.inf
    for cond, x in curves.items():
        m, s = x.mean(0) * scale, sem(x) * scale
        ax.plot(t, m, color=condition_colours()[cond], lw=3,
                label=cfg.COND_LABEL[cond])
        ax.fill_between(t, m - s, m + s, color=condition_colours()[cond],
                        alpha=.2, lw=0)
        src[f"{cond}_mean"], src[f"{cond}_sem"] = m, s
        top, bottom = max(top, (m + s).max()), min(bottom, (m - s).min())
    if chance is not None:
        ax.axhline(chance * scale, color="grey", ls="--", lw=2)
        bottom = min(bottom, chance * scale)
    ax.axvline(0, color="grey", ls="--", lw=2)
    if yrange is not None:
        bottom, top = yrange
    span = top - bottom
    # rows below the curves, from the bottom: first condition, second
    # condition (and the difference, if diff_below)
    low = bottom - (.09 if diff_below else .06) * span
    mid = bottom - (.06 if diff_below else .03) * span
    diff = bottom - .03 * span if diff_below else top + .05 * span
    bars = {"preview > chance": (low, cfg.C_PREVIEW),
            "no_preview > chance": (mid, cfg.C_NO_PREVIEW),
            "preview vs 0": (low, cfg.C_PREVIEW),
            "no_preview vs 0": (mid, cfg.C_NO_PREVIEW),
            "preview - no_preview": (diff, "k"),
            "first > chance": (low, cfg.C_FIRST),
            "second > chance": (mid, cfg.C_SECOND),
            "first - second": (diff, "k")}
    for c in clusters.itertuples():
        if c.test in bars:
            y, col = bars[c.test]
            ax.plot([c.start_ms, c.end_ms], [y, y], color=col, lw=4,
                    solid_capstyle="butt")
    if yrange is not None:
        ax.set_ylim(low - .04 * span,
                    top if diff_below else top + .1 * span)
    ax.set_xlim(t[0], t[-1])
    ax.set_xticks([x for x in (0, 200, 400, 600, 800, 1000) if x <= t[-1]])
    ax.set_xlabel("Time (ms)", fontsize=FONT)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.tick_params(labelsize=TICK_FONT)
    clean(ax)
    return pd.DataFrame(src)


def differences(ax, times, curves, clusters, colours, ylabel="",
                styles=None):
    """Mean +/- SEM of several difference waves with one row of cluster bars
    each, above the curves.

    `curves` maps a label -> (participants x time) difference, `clusters` the
    same label -> cluster table (columns start_ms, end_ms) and `colours` the
    label -> colour; `styles` optionally maps a label -> line style. Curves
    are drawn in the given order (later ones on top), the cluster bars in the
    reverse order from the top. Returns the plotted source data."""
    styles = styles or {}
    t = times * 1000
    src = {"time_ms": t}
    top, bottom = -np.inf, np.inf
    for label, x in curves.items():
        m, s = x.mean(0), sem(x)
        ax.plot(t, m, color=colours[label], lw=3, label=label,
                ls=styles.get(label, "-"))
        ax.fill_between(t, m - s, m + s, color=colours[label], alpha=.2,
                        lw=0)
        key = label.lower().replace(" ", "_")
        src[f"{key}_mean"], src[f"{key}_sem"] = m, s
        top, bottom = max(top, (m + s).max()), min(bottom, (m - s).min())
    ax.axhline(0, color="grey", ls="--", lw=2)
    ax.axvline(0, color="grey", ls="--", lw=2)
    span = top - bottom
    for i, label in enumerate(reversed(list(curves))):
        y = top + (.05 + .04 * i) * span
        for c in clusters[label].itertuples():
            ax.plot([c.start_ms, c.end_ms], [y, y], color=colours[label],
                    lw=4, solid_capstyle="butt")
    ax.set_xlim(t[0], t[-1])
    ax.set_xticks([x for x in (0, 200, 400, 600, 800, 1000) if x <= t[-1]])
    ax.set_xlabel("Time (ms)", fontsize=FONT)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.tick_params(labelsize=TICK_FONT)
    clean(ax)
    return pd.DataFrame(src)


def title(ax, text, **kw):
    """Panel title, drawn only if SHOW_TITLES."""
    if SHOW_TITLES:
        ax.set_title(text, **kw)


def save(fig, name, data=None):
    """Write the figure as an RGB PNG on white and as a vector PDF, and its
    source data to derivatives/source_data/<name>.tsv, so a figure and its
    source data cannot disagree."""
    from PIL import Image
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)
    path = cfg.FIGURES / name
    fig.savefig(path, bbox_inches="tight", facecolor="white",
                transparent=False)
    Image.open(path).convert("RGB").save(path, dpi=(fig.dpi, fig.dpi))
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight",
                facecolor="white")
    if data is not None:
        out = cfg.OUTPUT / "source_data"
        out.mkdir(parents=True, exist_ok=True)
        data.to_csv(out / (path.stem + ".tsv"), sep="\t", index=False,
                    float_format="%.6g", na_rep="n/a")
    return path
