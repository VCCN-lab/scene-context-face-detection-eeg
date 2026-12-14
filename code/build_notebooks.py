#!/usr/bin/env python3
"""
Generate the figure notebooks in ../notebooks.

The notebooks are written from here rather than by hand so that the analysis
code they contain cannot drift from the eegfaces package: each one imports the
package and calls it, and this script only assembles the cells.

Run: python3 build_notebooks.py
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks"

SETUP = '''import sys
from pathlib import Path

# The notebooks live next to the code, so the package is importable without
# installing anything. Nothing outside this release is referenced.
sys.path.insert(0, str(Path.cwd().parent / "code"))

import numpy as np
import matplotlib.pyplot as plt

from eegfaces import config as cfg
from eegfaces import data as D
from eegfaces import plotting as P
from eegfaces import stats as S

P.use_style()
print("participants:", len(D.participant_ids()),
      "(excluded:", ", ".join(sorted(cfg.EXCLUDE_PARTICIPANTS)) + ")")'''

DECODING_PANEL = '''def decoding_panel(analysis, fname, legend=False,
                   yrange=None, diff_below=False):
    prev, noprev = D.decoding_results(analysis)
    times = cfg.decoding_times(analysis)
    clusters = S.decoding_clusters(prev, noprev, times)
    fig, ax = plt.subplots(figsize=(12, 10))
    src = P.timecourse(ax, times,
                       {"no_preview": noprev, "preview": prev}, clusters,
                       chance=cfg.CHANCE,
                       ylabel=("Decoding accuracy (%)"
                               if analysis == "broadband"
                               else "Decoding AUC (%)"),
                       scale=100, yrange=yrange, diff_below=diff_below)
    P.title(ax, analysis, fontsize=P.FONT)
    if legend:
        ax.legend(frameon=False, fontsize=P.LEGEND_FONT)
    P.save(fig, fname, src)
    plt.show()
    display(clusters.round(4))'''


def md(text):
    """A markdown notebook cell holding `text`."""
    return {"cell_type": "markdown", "metadata": {},
            "source": text.splitlines(True)}


def code(text):
    """An unexecuted code notebook cell holding `text`."""
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(True)}


def notebook(cells):
    """An nbformat 4 notebook dict with a Python 3 kernel and `cells`."""
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5}


FIG3 = [
    md("""# Figure 3 — Decoding face location

**b** Broadband (evoked) decoding. **c-f** Time-frequency decoding in the
theta, alpha, beta and lower gamma bands.

Single trials, stratified 10-fold cross-validation. Broadband: linear SVM
(C = 0.001) on a 50 ms sliding window in 5 ms steps, standardization and PCA
(99% variance) within each training fold, balanced accuracy; **times are
window centers**. Frequency bands: RBF-kernel SVM on the single-trial band
power at every sample, AUC. Shading: SEM across participants.
Colored bars: clusters above chance; black bar: preview versus no preview
(cluster-based sign-permutation tests, 5000 permutations). Requires
`run_decoding.py`. All panels share one y-axis scale; the preview versus
no-preview bar is drawn below the curves."""),
    code(SETUP),
    code(DECODING_PANEL),
    md("Common y-axis: from the lowest mean - SEM over all five panels to "
       "60.5%, so that 60% is the top tick and no SEM band is cut off."),
    code('''bands = ["theta", "alpha", "beta", "gamma"]
ranges = []
for analysis in ["broadband"] + bands:
    for x in D.decoding_results(analysis):
        m, s = x.mean(0) * 100, P.sem(x) * 100
        ranges += [(m - s).min(), (m + s).max()]
assert max(ranges) <= 60.5
yrange = (min(ranges), 60.5)
yrange'''),
    md("## b — broadband"),
    code('decoding_panel("broadband", "fig3b_broadband.png", '
         'yrange=yrange, diff_below=True)'),
    md("## c-f — frequency bands"),
    code('''for panel, band in zip("cdef", bands):
    decoding_panel(band, f"fig3{panel}_{band}.png", yrange=yrange,
                   diff_below=True)'''),
]

SUPP_EVOKED = [
    md("""# Supplemental Figure S3 — Target-evoked responses

**a** Global field power (GFP) per condition. **b** Contralateral minus
ipsilateral activity over posterior electrodes (PO7, PO3, O1 / PO8, PO4, O2).
Black bars: preview versus no preview (cluster-based sign-permutation tests).
Requires `run_evoked_responses.py`."""),
    code(SETUP),
    code('''import run_evoked_responses as EVR

ids, m = EVR.measures()
sel = np.isin(ids, D.participant_ids())

for key, fname, ylabel in [("gfp", "suppfig3a_gfp.png", "GFP (µV)"),
                           ("lat", "suppfig3b_lateralization.png",
                            "Contra - ipsi (µV)")]:
    prev, noprev = m[f"{key}_preview"][sel], m[f"{key}_no_preview"][sel]
    clusters = S.cluster_table((prev - noprev) * 1e6, cfg.TIMES, 0,
                               "preview - no_preview")
    fig, ax = plt.subplots(figsize=(12, 10))
    src = P.timecourse(ax, cfg.TIMES, {"no_preview": noprev, "preview": prev},
                       clusters, chance=0 if key == "lat" else None,
                       ylabel=ylabel, scale=1e6)
    if key == "gfp":
        ax.legend(frameon=False, fontsize=P.LEGEND_FONT)
    P.save(fig, fname, src)
    plt.show()
    display(clusters.round(4))'''),
]

SUPP_INDUCED_TF = [
    md("""# Supplemental Figure S4 — Evoked and induced parts of band effects

**a-b** Induced-only decoding: the phase-locked response is removed from every
trial before the Morlet transform (each trial minus the average of the other
trials of its side and condition), and the remaining non-phase-locked alpha and
beta power is decoded with the same RBF SVM as in Figure 3c-d.

**c-d** Preview minus no preview in the lateralization of posterior alpha
(c) and beta (d) power, (contra - ipsi) / (contra + ipsi) relative to the face,
over PO7/PO3/O1 and PO8/PO4/O2: total (single-trial) power, induced power
(evoked response removed) and evoked power (power of the ERP). Negative values:
stronger contralateral power decrease with preview. Total power is dashed.
Bars above the curves: clusters where the conditions differ
(cluster-based sign-permutation tests), in the color of the power estimate.
The lateralization of each condition is plotted at the end of this notebook.
Requires `run_decoding.py` and `run_band_lateralization.py`."""),
    code(SETUP),
    code(DECODING_PANEL),
    code('''for panel, band in zip("ab", ["alpha", "beta"]):
    decoding_panel(f"induced_{band}",
                   f"suppfig4{panel}_induced_{band}.png",
                   legend=panel == "a")'''),
    code('''import pandas as pd
import run_band_lateralization as BL

ids, m = BL.measures()
table = BL.clusters(ids, m)
sel = np.isin(ids, D.participant_ids())
colours = {"Total": "k", "Induced": cfg.C_INDUCED, "Evoked": cfg.C_EVOKED}
for panel, band in zip("cd", cfg.INDUCED_BANDS):
    curves, clusters = {}, {}
    for kind in ("evoked", "induced", "total"):      # drawn bottom to top
        label = kind.capitalize()
        curves[label] = (m[f"{band}/{kind}/preview"][sel]
                         - m[f"{band}/{kind}/no_preview"][sel])
        clusters[label] = table[(table["band"] == band)
                                & (table["power"] == kind)
                                & (table["test"] == "preview - no_preview")]
    fig, ax = plt.subplots(figsize=(12, 10))
    src = P.differences(ax, cfg.TIMES, curves, clusters, colours,
                        ylabel=f"Lateralization difference ({band})",
                        styles={"Total": "--"})
    if panel == "c":                     # one legend for both panels
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False,
                  fontsize=P.LEGEND_FONT, loc="lower right")
    P.save(fig, f"suppfig4{panel}_{band}_lateralization_difference.png", src)
    plt.show()
    display(pd.concat(clusters.values()).round(4))'''),
    md("""Each condition separately (not in the figure): lateralization of
total, induced and evoked power per condition, with the clusters against zero
(colored bars) and between conditions (black bars)."""),
    code('''for band in cfg.INDUCED_BANDS:
    for kind in BL.KINDS:
        curves = {c: m[f"{band}/{kind}/{c}"][sel] for c in cfg.CONDITIONS}
        clusters = table[(table["band"] == band) & (table["power"] == kind)]
        fig, ax = plt.subplots(figsize=(12, 10))
        P.timecourse(ax, cfg.TIMES, curves, clusters, chance=0,
                     ylabel=f"{band} lateralization, {kind}")
        ax.legend(frameon=False, fontsize=P.LEGEND_FONT)
        plt.show()'''),
]

SUPP_CONTROLS = [
    md("""# Supplemental Figures S1 and S2 — Decoding controls

**S1** Face location decoded separately from the first and the second
presentation of each scene (each scene was shown once as recorded and once
mirrored, in different conditions; conditions pooled). Black bar: first versus
second presentation.

**S2** Eventual face location decoded from the preview-locked EEG of the
preview condition (0 = preview onset; preview 0-250 ms, noise mask 250-300 ms,
fixation until the target at 800 ms).

Same classifier as Figure 3b (linear SVM, 50 ms windows, times are window
centers). Colored bars: clusters above chance. Requires
`run_control_decoding.py`."""),
    code(SETUP),
    code("""import pandas as pd
import run_control_decoding as RC

table = pd.concat([RC.clusters(a) for a in cfg.CONTROL_ANALYSES],
                  ignore_index=True)
for analysis, fname in [("presentation", "suppfig1_presentation.png"),
                        ("preview_interval", "suppfig2_preview_interval.png")]:
    res = RC.results(analysis)
    clusters = table[table["analysis"] == analysis]
    fig, ax = plt.subplots(figsize=(12, 10))
    src = P.timecourse(ax, cfg.decoding_times(analysis), res, clusters,
                       chance=cfg.CHANCE, ylabel="Decoding accuracy (%)",
                       scale=100)
    # S1: shifted right, past the axis end, to clear the curves
    ax.legend(frameon=False, fontsize=P.LEGEND_FONT, loc="upper right",
              handlelength=1.5,
              bbox_to_anchor=(1.12, 1.04) if analysis == "presentation"
              else None)
    P.save(fig, fname, src)
    plt.show()
    display(clusters.round(4))"""),
]

NOTEBOOKS = {
    "figure3_decoding.ipynb": FIG3,
    "supplementary_evoked.ipynb": SUPP_EVOKED,
    "supplementary_induced_tf.ipynb": SUPP_INDUCED_TF,
    "supplementary_controls.ipynb": SUPP_CONTROLS,
}


def main():
    """Write every notebook."""
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        (OUT / name).write_text(json.dumps(notebook(cells), indent=1) + "\n")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
