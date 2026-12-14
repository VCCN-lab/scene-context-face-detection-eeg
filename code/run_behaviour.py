"""
The behavioural face-localisation study (Results, Fig. 2): response time and
accuracy in the preview and no-preview conditions, the preview x image version
control ANOVA, and the image-level split-half reliabilities.

    python code/run_behaviour.py

Also the image-wise preview effect against preview-target pixel similarity
(Results; Supplemental Note 5). Writes derivatives/stats/behaviour*.tsv and
the two panels of Fig. 2 (figures/fig2a_rt.png, fig2b_accuracy.png).
"""

import numpy as np
import pandas as pd
from scipy import stats

from eegfaces import config as cfg
from eegfaces import plotting as P

CONDS = ("preview", "no_preview")


def load():
    return pd.read_csv(cfg.BEHAVIOUR / "trials.tsv", sep="\t",
                       na_values="n/a")


def per_participant(trials, dv, by=("condition",)):
    """Participant x condition means of `dv` (rt over answered trials)."""
    t = trials.dropna(subset=["rt"]) if dv == "rt" else trials
    return t.groupby(["participant_id", *by])[dv].mean().unstack(list(by))


def paired(a, b):
    """Paired t test of a vs b with Cohen's d_av and dz."""
    t = stats.ttest_rel(a, b)
    diff = a - b
    return dict(mean_a=a.mean(), sd_a=a.std(ddof=1), mean_b=b.mean(),
                sd_b=b.std(ddof=1), t=t.statistic, df=len(a) - 1,
                p=t.pvalue,
                d_av=diff.mean()
                / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2),
                dz=diff.mean() / diff.std(ddof=1))


def anova_2x2(m):
    """Repeated-measures 2 x 2 ANOVA (condition x image version) on a
    participant x (condition, version) table. With two levels per factor each
    F(1, n-1) equals the squared one-sample t of the participants' contrast."""
    pv, nv = "preview", "no_preview"
    o, r = "original", "mirrored"
    contrasts = {
        "condition": (m[(nv, o)] + m[(nv, r)] - m[(pv, o)] - m[(pv, r)]) / 2,
        "image_version": (m[(pv, r)] + m[(nv, r)]
                          - m[(pv, o)] - m[(nv, o)]) / 2,
        "interaction": m[(pv, o)] - m[(pv, r)] - m[(nv, o)] + m[(nv, r)],
    }
    rows = []
    for name, c in contrasts.items():
        t = stats.ttest_1samp(c, 0)
        f = t.statistic ** 2
        df2 = len(c) - 1
        rows.append(dict(effect=name, F=f, df1=1, df2=df2, p=t.pvalue,
                         eta_p2=f / (f + df2)))
    return pd.DataFrame(rows)


def image_scores(trials, participants):
    """Per-image mean RT in each condition over the given participants."""
    t = trials[trials.participant_id.isin(participants)].dropna(subset=["rt"])
    return t.groupby(["image_id", "condition"]).rt.mean().unstack()


def spearman_brown(r):
    return 2 * r / (1 + r)


def reliability(trials, n_splits=cfg.N_SPLITS, seed=cfg.STATS_SEED):
    """Split-half reliability across participants of per-image RTs in each
    condition, of the per-image preview effect (no-preview - preview) and of
    per-image RTs collapsed over conditions."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(trials.participant_id.unique()))
    measures = {
        "preview": lambda s: s["preview"],
        "no_preview": lambda s: s["no_preview"],
        "preview_effect": lambda s: s["no_preview"] - s["preview"],
        "collapsed": lambda s: s[["preview", "no_preview"]].mean(axis=1),
    }
    rs = {k: [] for k in measures}
    for _ in range(n_splits):
        perm = rng.permutation(ids)
        half = len(ids) // 2
        a = image_scores(trials, perm[:half])
        b = image_scores(trials, perm[half:])
        for k, f in measures.items():
            x, y = f(a), f(b)
            ok = x.notna() & y.notna()
            rs[k].append(stats.pearsonr(x[ok], y[ok])[0])
    return pd.DataFrame([dict(measure=k, mean_r=np.mean(v),
                              spearman_brown=spearman_brown(np.mean(v)),
                              n_splits=n_splits) for k, v in rs.items()])


def pixel_similarity(trials):
    """Pearson and Spearman correlation over scenes between the preview-target
    pixel similarity and the preview effect (ms; correct trials)."""
    sim = pd.read_csv(cfg.BEHAVIOUR / "pixel_similarity.tsv", sep="\t")
    m = (trials[trials.correct == 1].groupby(["image_id", "condition"])
         .rt.mean().unstack())
    effect = ((m["no_preview"] - m["preview"]) * 1000).rename("effect_ms")
    d = sim.merge(effect.reset_index(), on="image_id")
    r = stats.pearsonr(d.cosine_similarity, d.effect_ms)
    rho = stats.spearmanr(d.cosine_similarity, d.effect_ms)
    return d, dict(n_images=len(d), pearson_r=r[0], pearson_p=r[1],
                   spearman_rho=rho[0], spearman_p=rho[1])


def figure(m, scale, ylabel, step, p, name):
    """Paired box plot (one grey line per participant), as Fig. 2."""
    import matplotlib.pyplot as plt
    P.use_style()
    a, b = m["preview"].values * scale, m["no_preview"].values * scale
    fig, ax = plt.subplots(figsize=(5, 7))
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], color="grey", lw=.6, alpha=.5, zorder=1)
    box = ax.boxplot([a, b], positions=[0, 1], widths=.5, patch_artist=True,
                     showfliers=False, zorder=2,
                     medianprops=dict(color="k", lw=2))
    for patch, c in zip(box["boxes"], CONDS):
        patch.set_facecolor(P.condition_colours()[c])
        patch.set_edgecolor("k")
    lo = np.floor(min(a.min(), b.min()) / step) * step
    hi = np.ceil(max(a.max(), b.max()) / step) * step
    ax.set_ylim(lo, hi + .12 * (hi - lo))
    stars = ("***" if p < .001 else "**" if p < .01 else "*" if p < .05
             else "n.s.")
    ax.text(.5, 1, stars, ha="center", va="top", transform=ax.transAxes,
            fontsize=P.FONT * .8)
    ax.set_xticks([0, 1], ["Preview", "No Preview"])
    ax.set_ylabel(ylabel, fontsize=P.FONT * .85)
    ax.tick_params(labelsize=P.TICK_FONT)
    P.clean(ax)
    data = pd.DataFrame({"participant_id": m.index, "preview": a,
                         "no_preview": b})
    P.save(fig, name, data)
    plt.close(fig)


def similarity_figure(d, name):
    """Scatter of the image-wise preview effect against preview-target pixel
    similarity with the least-squares line (Supplemental Fig. S5)."""
    import matplotlib.pyplot as plt
    P.use_style()
    x, y = d.cosine_similarity.values, d.effect_ms.values
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(x, y, s=25, color="grey", alpha=.6, lw=0)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, intercept + slope * xs, color="k", lw=3)
    ax.axhline(0, color="grey", ls="--", lw=2)
    ax.set_xlabel("Pixel-wise cosine similarity", fontsize=P.FONT)
    ax.set_ylabel("Preview benefit (ms)", fontsize=P.FONT)
    ax.tick_params(labelsize=P.TICK_FONT)
    P.clean(ax)
    P.save(fig, name, d[["image_id", "cosine_similarity", "effect_ms"]])
    plt.close(fig)


def main():
    trials = load()
    n = trials.participant_id.nunique()
    out = cfg.OUTPUT / "stats"
    out.mkdir(parents=True, exist_ok=True)
    print(f"N = {n}; {int(trials.rt.isna().sum())} trials without a response "
          "left out of the RT means")

    rows = []
    rt = per_participant(trials, "rt")
    acc = per_participant(trials, "correct")
    for name, m, scale in [("rt_ms", rt, 1000), ("accuracy_pct", acc, 100)]:
        r = paired(m["preview"] * scale, m["no_preview"] * scale)
        rows.append(dict(measure=name, **r))
        print(f"{name:13s} preview {r['mean_a']:.2f} (SD {r['sd_a']:.2f}) vs "
              f"no preview {r['mean_b']:.2f} (SD {r['sd_b']:.2f}): "
              f"t({r['df']}) = {r['t']:.2f}, p = {r['p']:.2g}, "
              f"d_av = {r['d_av']:.2f}, dz = {r['dz']:.2f}")
    print(f"mean RT over conditions: {rt.values.mean() * 1000:.0f} ms")
    pd.DataFrame(rows).to_csv(out / "behaviour.tsv", sep="\t", index=False,
                              float_format="%.6g")

    aov = anova_2x2(per_participant(trials, "rt",
                                    by=("condition", "image_version")))
    print("\nRT ANOVA, condition x image version:")
    for r in aov.itertuples():
        print(f"  {r.effect:14s} F({r.df1}, {r.df2}) = {r.F:.2f}, "
              f"p = {r.p:.3g}, eta_p2 = {r.eta_p2:.3f}")
    aov.to_csv(out / "behaviour_anova.tsv", sep="\t", index=False,
               float_format="%.6g")

    rel = reliability(trials)
    print("\nimage-level split-half reliability (Spearman-Brown):")
    for r in rel.itertuples():
        print(f"  {r.measure:15s} r = {r.spearman_brown:.2f}")
    rel.to_csv(out / "behaviour_reliability.tsv", sep="\t", index=False,
               float_format="%.6g")

    if (cfg.BEHAVIOUR / "pixel_similarity.tsv").exists():
        d, px = pixel_similarity(trials)
        print(f"\npixel similarity vs preview effect ({px['n_images']} "
              f"scenes): r = {px['pearson_r']:+.3f}, "
              f"p = {px['pearson_p']:.3f}; "
              f"rho = {px['spearman_rho']:+.3f}, p = {px['spearman_p']:.3f}")
        pd.DataFrame([px]).to_csv(out / "behaviour_pixel_similarity.tsv",
                                  sep="\t", index=False, float_format="%.6g")
        similarity_figure(d, "suppfig5_pixel_similarity.png")

    figure(rt, 1000, "Response time (ms)", 100, rows[0]["p"], "fig2a_rt.png")
    figure(acc, 100, "Accuracy (%)", 1, rows[1]["p"], "fig2b_accuracy.png")


if __name__ == "__main__":
    main()
