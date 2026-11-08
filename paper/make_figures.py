"""Generate the manuscript figures (vector PDF, greyscale-safe) from existing result files.

usage: python paper/make_figures.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from _src import (EMOTIONS, EMO_LABEL, HOLDOUT_MODELS, HYP, MODEL_NAME_PLAIN, PAPER, PRIMARY, R, composition,  # noqa: E402
                  holdout_per_seed, posthoc_per_seed, results, selection, tint, val_per_seed)

OUT = PAPER / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
MARGIN = 0.005
MARK = {"R1": ("o", "k"), "NO_ATTR": ("s", "0.35"), "AGF_ONLY": ("D", "0.35"), "NO_ECSA": ("^", "0.35"),
        "WEIGHTED": ("v", "k"), "PROBE": ("P", "k"), "MLP": ("X", "0.35"), "R3": ("*", "k"), "R3_MF1": ("h", "0.55")}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ 1 pipeline + ablation map
def fig_pipeline():
    fig = plt.figure(figsize=(7.2, 3.9))
    ax = fig.add_axes([0, 0.30, 1, 0.70])
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, s, fill="white", lw=0.8, ls="-", fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fill, ec="k", lw=lw, ls=ls))
        ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs)

    def arr(x0, y0, x1, y1, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", ls=ls,
                                                             shrinkA=1, shrinkB=1))

    box(0.5, 20, 9, 10, "painting\n(WikiArt)")
    box(14, 37, 17, 9, "frozen CLIP\nViT-L/14@336", fill="0.85")
    box(14, 20, 17, 9, "28 measurable\nattributes", fill="0.95")
    box(14, 3, 17, 9, "describe(): 27\nsentences $\\to$ CLIP text", fill="0.95")
    for y in (41.5, 24.5, 7.5):
        arr(9.5, 25, 14, y)
    box(36, 41, 13, 6, "global $g$ (768)")
    box(36, 32, 13, 6, "patches 7$\\times$7$\\times$1024")
    box(36, 21.5, 13, 6, "attributes $a$ (28)")
    box(36, 4.5, 13, 6, "attr. text $t$ (768)")
    arr(31, 43, 36, 44); arr(31, 40, 36, 35); arr(31, 24.5, 36, 24.5); arr(31, 7.5, 36, 7.5)
    ax.text(42.5, 15.5, "three views of the\nsame image statistics\n($t$ is a function of 4 of the 28 $a$)",
            ha="center", va="center", fontsize=6, style="italic")
    box(55, 8, 15, 22, "AGF\nper-input projection\n$\\to$ sigmoid gate\n$\\to$ fusion\n$h \\in \\mathbb{R}^{128}$")
    arr(49, 44, 55, 29); arr(49, 24.5, 55, 22); arr(49, 7.5, 55, 12)
    box(74, 31, 12, 9, "ECSA\n9 class queries\nover patches", ls="--")
    arr(49, 35, 74, 35.5, ls="--")
    arr(70, 27, 74, 33)
    box(74, 13, 12, 7, "linear head")
    arr(70, 17, 74, 16.5)
    box(90, 20, 9.5, 10, "softmax\n$\\hat p \\in \\Delta^8$\nvs. votes $y$")
    arr(86, 16.5, 90, 23); arr(86, 35.5, 90, 27)
    ax.text(88, 32.5, "+", fontsize=9)

    # ablation map
    ax2 = fig.add_axes([0.08, 0.0, 0.88, 0.27])
    comps = ["global $g$", "attributes $a$", "attr. text $t$", "AGF gate", "ECSA", "loss weights"]
    conds = [("R1", [1, 1, 1, 1, 1, 0]), ("$-$attributes (H1)", [1, 0, 0, 1, 1, 0]),
             ("AGF-only (H2)", [1, 0, 0, 1, 0, 0]), ("$-$ECSA (H3)", [1, 1, 1, 1, 0, 0]),
             ("class-weighted (H4)", [1, 1, 1, 1, 1, 1]), ("linear probe (H5)", [1, 0, 0, 0, 0, 0]),
             ("MLP", [1, 0, 0, 0, 0, 0])]
    M = np.array([c[1] for c in conds])
    ax2.imshow(M.T, cmap="Greys", vmin=-0.4, vmax=1.6, aspect="auto")
    ax2.set_xticks(range(len(conds))); ax2.set_xticklabels([c[0] for c in conds], fontsize=6.5)
    ax2.set_yticks(range(len(comps))); ax2.set_yticklabels(comps, fontsize=6.5)
    ax2.tick_params(length=0)
    for s in ax2.spines.values():
        s.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax2.text(i, j, "$\\checkmark$" if M[i, j] else "--", ha="center", va="center", fontsize=7,
                     color="w" if M[i, j] else "0.3")
    ax2.xaxis.tick_top()
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ 2 forest plot
def fig_forest():
    H = results()["primary"][PRIMARY]["hypotheses"]
    lab = {"H1": "H1  $-$attributes $-$ R1\n(equivalence)", "H2": "H2  AGF-only $-$ R1\n(superiority)",
           "H3": "H3  R1 $-$ (no ECSA)\n(compound)", "H4": "H4  weighted $-$ R1\n(compound)",
           "H5": "H5  probe $-$ R1\n(equivalence)"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(HYP))[::-1]
    for ax, met in zip(axs, ["softCE", "macro-F1"]):
        if met == "softCE":
            ax.axvspan(-MARGIN, MARGIN, color="0.88", lw=0)
        ax.axvline(0, color="k", lw=0.6)
        for yi, h in zip(y, HYP):
            x = H[h]
            d = x["diff"][met]
            lo, hi = x["ci95"][met]
            ax.plot([lo, hi], [yi, yi], color="k", lw=1.0)
            if met == "softCE" and "ci90_softCE" in x:
                ax.plot(x["ci90_softCE"], [yi, yi], color="k", lw=3.2, solid_capstyle="butt")
            primary = met == "softCE" or h in ("H3", "H4")
            ax.plot(d, yi, "o", ms=5, mfc="k" if (primary and x["supported_at_0.05"]) else "w", mec="k", mew=1)
            if met == "softCE":
                ax.text(0.0105, yi, "supported" if x["supported_at_0.05"] else "rejected", va="center",
                        fontsize=6.5, style="italic")
        ax.set_yticks(y); ax.set_yticklabels([lab[h] for h in HYP], fontsize=7)
        ax.set_xlabel("$\\Delta$ softCE (A $-$ B; lower = A better)" if met == "softCE"
                      else "$\\Delta$ macro-F1 (A $-$ B; higher = A better)")
    axs[0].set_xlim(-0.0075, 0.0135)
    fig.tight_layout()
    save(fig, "fig2_forest")


# ------------------------------------------------------------------ 3 trade-off
def fig_tradeoff():
    P = results()["primary"][PRIMARY]["models"]
    SV = results()["seed_variability"]
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for m in HOLDOUT_MODELS:
        x, sx = SV[m]["softCE"]
        yv, sy = SV[m]["macro-F1"]
        assert abs(x - P[m]["metrics"]["softCE"]) < 1e-6
        mk, c = MARK[m]
        ax.errorbar(x, yv, xerr=sx, yerr=sy, fmt=mk, color=c, mfc=c, ms=6 if mk != "*" else 9, lw=0.7, capsize=1.5,
                    label=MODEL_NAME_PLAIN[m])
    ax.set_xlabel("holdout softCE (lower = better distribution fit)")
    ax.set_ylabel("holdout macro-F1 (unique-top)")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.3)
    ax.invert_xaxis()
    fig.tight_layout()
    save(fig, "fig3_tradeoff")


# ------------------------------------------------------------------ 4 per-class F1
def fig_perclass():
    p = posthoc_per_seed()
    sup = composition()["holdout"]["unique_top_counts"]
    ms = [("R1", "white", ""), ("WEIGHTED", "0.55", ""), ("R3", "0.15", "")]
    hatches = {"R1": "", "WEIGHTED": "////", "R3": ""}
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    x = np.arange(len(EMOTIONS))
    w = 0.26
    for k, (m, col, _) in enumerate(ms):
        d = p[p.model == m]
        mu = [d[f"F1 {e}"].mean() for e in EMOTIONS]
        sd = [d[f"F1 {e}"].std(ddof=1) for e in EMOTIONS]
        ax.bar(x + (k - 1) * w, mu, w, yerr=sd, color=col, ec="k", lw=0.6, hatch=hatches[m],
               error_kw=dict(lw=0.6, capsize=1.5), label=MODEL_NAME_PLAIN[m])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{EMO_LABEL[e]}\n($n$={sup[e]:,})" for e in EMOTIONS], fontsize=7)
    ax.set_ylabel("F1 (holdout, unique-top)")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.set_ylim(0, 0.8)
    fig.tight_layout()
    save(fig, "fig4_perclass")


# ------------------------------------------------------------------ 5 val vs holdout
def val_softce_per_seed(cond):
    if cond == "R3":  # not in the s1/s1b tables: selected value from each run's history (min val softCE)
        return np.array([min(e["sel_soft_ce"] for e in json.loads(
            (R / f"revision_B/step1/R3_s{s}/history.json").read_text())) for s in selection()["seeds"]])
    v = val_per_seed()
    return v[v.condition == cond].sort_values("seed").softCE.to_numpy()


def fig_replication():
    hp = holdout_per_seed()
    pairs = [("no_attr", "NO_ATTR", "$-$attributes (H1)"), ("agf_only", "AGF_ONLY", "AGF-only (H2)"),
             ("no_ecsa", "NO_ECSA", "$-$ECSA (H3)"), ("weighted", "WEIGHTED", "class-weighted (H4)"),
             ("probe100_lr1e-3", "PROBE", "linear probe (H5)"), ("mlp", "MLP", "MLP"),
             ("R3", "R3", "R3")]
    H = results()["primary"][PRIMARY]["hypotheses"]
    BOOT = {H[h]["B"] if H[h]["A"] == "R1" else H[h]["A"]: h for h in HYP}
    v_r1 = val_softce_per_seed("R1")
    h_r1 = hp[hp.model == "R1"].sort_values("run").softCE.to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    y = np.arange(len(pairs))[::-1]
    for yi, (vc, hk, lab) in zip(y, pairs):
        vm, vlo, vhi = tint(val_softce_per_seed(vc) - v_r1)
        hm, hlo, hhi = tint(hp[hp.model == hk].sort_values("run").softCE.to_numpy() - h_r1)
        ax.plot([vlo, vhi], [yi + 0.15] * 2, color="0.5", lw=1.2)
        ax.plot(vm, yi + 0.15, "o", mfc="w", mec="0.4", ms=5, label="validation" if yi == y[0] else None)
        ax.plot([hlo, hhi], [yi - 0.15] * 2, color="k", lw=0.8)
        if hk in BOOT:  # pre-registered artwork-bootstrap 95% CI of the per-seed-mean contrast, as condition - R1
            x = H[BOOT[hk]]
            sg = -1 if x["A"] == "R1" else 1
            lo, hi = sorted(sg * np.array(x["ci95"]["softCE"]))
            assert abs(sg * x["diff"]["softCE"] - hm) < 1e-5, (hk, hm)
            ax.plot([lo, hi], [yi - 0.15] * 2, color="k", lw=3.2, solid_capstyle="butt",
                    label="holdout, artwork bootstrap 95% CI" if hk == "NO_ATTR" else None)
        ax.plot(hm, yi - 0.15, "s", mfc="k", mec="k", ms=4.5, label="fresh holdout" if yi == y[0] else None)
    ax.axvline(0, color="k", lw=0.6)
    ax.axvspan(-MARGIN, MARGIN, color="0.9", lw=0, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([p[2] for p in pairs], fontsize=7)
    ax.set_xlabel("$\\Delta$ softCE vs. R1 (condition $-$ R1; thin: 95% seed $t$-interval)")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=3, handlelength=1.6)
    fig.tight_layout()
    save(fig, "fig5_replication")


if __name__ == "__main__":
    for fn in [fig_pipeline, fig_forest, fig_tradeoff, fig_perclass, fig_replication]:
        fn()
