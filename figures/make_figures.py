"""Figs 1-4 of the paper in Nature Communications style (Arial, 7-8 pt at 180 mm width, no red/green).

Every plotted value is read from a table written by analysis/study_model_agreement.py; nothing is typed in.

    python figures/make_figures.py [--results results/study_model] [--long data/study_item_scores.csv] [--out figures]

Fig. 1  study design (numbers from supp_table2_coverage.csv)
Fig. 2  model against clinician total scores under full context (needs the patient-level long table, --long)
Fig. 3  item-level weighted kappa with 95% CIs (supp_table1_item_kappa.csv)
Fig. 4  agreement under full, masked and partial context (table2_scale_level.csv)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "svg.fonttype": "none",
})
MM = 1 / 25.4
NAVY, BLUE, LIGHT, ORANGE, GREY = "#1f4e79", "#3b7dbf", "#a9c8e6", "#e07b39", "#8c8c8c"
OUT = "."


def panel_label(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1
def fig1(results):
    cov = pd.read_csv(os.path.join(results, "supp_table2_coverage.csv")).set_index("group").n
    n_all = cov["Analysed: any clinician rating (HAM-D, HAM-A or MADRS)"]
    n = {i: cov[f"{i}: all items rated (scale-level analysis)"] for i in ("HAM-D", "HAM-A", "MADRS")}
    fig = plt.figure(figsize=(180 * MM, 72 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 180); ax.set_ylim(0, 72); ax.axis("off")
    cols = [
        ("a", "Clinical corpus", [
            ("History-taking interviews", f"{n_all} outpatients, AIIMS Delhi\nHindi, English or code-mixed\nrecorded and transcribed"),
            ("Clinician reference ratings", f"HAM-D (n = {n['HAM-D']}), MADRS (n = {n['MADRS']}),\nHAM-A (n = {n['HAM-A']}); rated at the\nsame visit, not in the transcript"),
        ]),
        ("b", "Context conditions", [
            ("Full context", "complete transcript"),
            ("Masked context", "3–5 item-relevant passages\nreplaced by [MASKED]"),
            ("Partial context", "first 40% of patient\nutterances retained"),
        ]),
        ("c", "Item-level inference", [
            ("Domain-adapted model", "LLaMA 3.2-3B for history taking; no\nscoring-specific fine-tuning"),
            ("Instrument-specific prompt", "role, transcript, item anchors,\nJSON output specification"),
            ("Output", "a severity score for every\nitem of every instrument"),
        ]),
        ("d", "Evaluation", [
            ("Item level", "weighted Cohen’s κ vs\nclinician rating"),
            ("Scale level", "Pearson r, Spearman ρ, ICC,\nMAE, Bland–Altman"),
            ("Comparison", "LLaMA 3B, 8B and 70B, no domain\nadaptation, same transcripts"),
        ]),
    ]
    w, gap, x0 = 40.5, 5.5, 1.5
    for k, (lab, title, boxes) in enumerate(cols):
        x = x0 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1.5), w, 66, boxstyle="round,pad=0,rounding_size=2",
                                    fc="#f4f7fb", ec=GREY, lw=0.6))
        ax.text(x + 1.5, 69.5, lab, fontsize=9, fontweight="bold", va="center")
        ax.text(x + w / 2, 64, title, fontsize=7.5, fontweight="bold", ha="center", va="center")
        n = len(boxes); top, bottom = 60, 4
        h = (top - bottom - (n - 1) * 3) / n
        for j, (head, body) in enumerate(boxes):
            y = top - (j + 1) * h - j * 3
            fc = [LIGHT, "#d7e6f4", "#fbe3d3"][j] if k == 1 else "white"
            ax.add_patch(FancyBboxPatch((x + 2, y), w - 4, h, boxstyle="round,pad=0,rounding_size=1.2",
                                        fc=fc, ec=NAVY, lw=0.6))
            ax.text(x + w / 2, y + h * 0.70, head, fontsize=7, fontweight="bold", ha="center", va="center")
            ax.text(x + w / 2, y + h * 0.33, body, fontsize=6.3, ha="center", va="center", linespacing=1.25)
            if k == 2 and j < n - 1:
                ax.annotate("", (x + w / 2, y - 2.8), (x + w / 2, y), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=NAVY))
        if k < 3:
            ax.annotate("", (x + w + gap - 0.3, 34), (x + w + 0.3, 34),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    save(fig, "Fig1_study_design")


# ---------------------------------------------------------------- Fig. 2
MAXTOT = {"HAM-D": 52, "HAM-A": 56, "MADRS": 60}


def fig2(results, long):
    """Model against clinician total scores, full context, transcripts with every item rated."""
    if not (long and os.path.exists(long)):
        print("Fig. 2 skipped: no patient-level long table (--long)")
        return
    df = pd.read_csv(long, dtype={"transcript_id": str})
    df = df[df.condition == "full"]
    t2 = pd.read_csv(os.path.join(results, "table2_scale_level.csv"))
    t2 = t2[t2.condition == "full"].set_index("instrument")
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 64 * MM))
    for i, (ax, name) in enumerate(zip(axes, ("HAM-D", "MADRS", "HAM-A"))):
        g = df[df.instrument == name]
        g = g[g.groupby("transcript_id").ref.transform(lambda x: x.notna().all())]
        t = g.groupby("transcript_id")[["pred", "ref"]].sum()
        hi = max(t.pred.max(), t.ref.max()) + 3
        ax.plot([0, hi], [0, hi], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(t.ref, t.pred, s=14, color=BLUE, edgecolor="black", lw=0.3, alpha=0.85, zorder=2)
        r = t2.loc[name]
        ax.text(0.04, 0.96, f"n = {int(r.n)}\nr = {r.pearson_r:.2f} ({r.r_lo:.2f}–{r.r_hi:.2f})\n"
                            f"ICC = {r.icc21:.2f}\nMAE = {r.mae:.2f}", transform=ax.transAxes, va="top", fontsize=6.3)
        ax.set_xlim(-1, hi); ax.set_ylim(-1, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"Clinician {name} total"); ax.set_ylabel(f"Model {name} total")
        panel_label(ax, "abc"[i], x=-0.14)
    fig.tight_layout(w_pad=1.5)
    save(fig, "Fig2_total_scores")


# ---------------------------------------------------------------- Fig. 3
SHORT = {"Feelings of guilt": "Guilt", "Insomnia: early": "Insomnia (early)", "Insomnia: middle": "Insomnia (middle)",
         "Insomnia: late": "Insomnia (late)", "Work and activities": "Work/activities",
         "Anxiety, psychic": "Anxiety (psychic)", "Anxiety, somatic": "Anxiety (somatic)",
         "Somatic symptoms, gastrointestinal": "Somatic (gastrointestinal)",
         "General somatic symptoms": "Somatic (general)", "Concentration difficulties": "Concentration",
         "Cardiovascular symptoms": "Cardiovascular", "Respiratory symptoms": "Respiratory",
         "Gastrointestinal symptoms": "Gastrointestinal", "Genitourinary symptoms": "Genitourinary",
         "Autonomic symptoms": "Autonomic"}
BAND_COL = [(0.20, GREY, "Slight or poor (≤ 0.20)"), (0.40, ORANGE, "Fair (0.21–0.40)"),
            (0.60, LIGHT, "Moderate (0.41–0.60)"), (0.80, BLUE, "Substantial (0.61–0.80)"),
            (1.00, NAVY, "Almost perfect (0.81–1.00)")]


def band_colour(k):
    for hi, col, _ in BAND_COL:
        if round(k, 2) <= hi:
            return col
    return "black"


def fig3(results):
    """Item-level weighted kappa with bootstrap 95% CIs, all items of the three clinician-rated scales."""
    t = pd.read_csv(os.path.join(results, "supp_table1_item_kappa.csv"))
    panels = [i for i in ("HAM-D", "HAM-A", "MADRS") if i in set(t.instrument)]
    fig, axes = plt.subplots(1, len(panels), figsize=(180 * MM, 86 * MM))
    for i, (ax, name) in enumerate(zip(axes, panels)):
        d = t[t.instrument == name].sort_values("item", ascending=False)
        ys = range(len(d))
        ax.axvspan(0.405, 0.605, color="#eef2f7", zorder=0)
        for b in (0.205, 0.405, 0.605, 0.805):
            ax.axvline(b, color=GREY, lw=0.4, ls=(0, (2, 2)), zorder=1)
        ax.axvline(0, color="black", lw=0.5, zorder=1)
        ax.hlines(ys, d.ci_lo, d.ci_hi, color="black", lw=0.6, zorder=2)
        ax.scatter(d.kappa, ys, s=15, c=[band_colour(k) for k in d.kappa], edgecolor="black", lw=0.4, zorder=3)
        for y, k in zip(ys, d.kappa):
            ax.text(1.03, y, f"{k:.2f}", va="center", ha="left", fontsize=6, clip_on=False)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([f"{n} {SHORT.get(s, s)}" for n, s in zip(d.item, d.item_name)])
        ax.set_xlim(-0.3, 1.0); ax.set_xticks([0, 0.4, 0.8]); ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_xlabel("Weighted κ (95% CI)")
        ax.set_title(f"{name} (n = {d.n.min()}–{d.n.max()})" if d.n.min() != d.n.max() else f"{name} (n = {d.n.min()})",
                     fontsize=7.5, fontweight="bold")
        panel_label(ax, "abc"[i], x=-0.62, y=1.03)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc=c, mec="black", mew=0.4, ms=4.5, label=l) for _, c, l in BAND_COL]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(w_pad=2.2, rect=(0, 0.04, 1, 1))
    save(fig, "Fig3_item_kappa")


# ---------------------------------------------------------------- Fig. 4
def fig4(results):
    """Scale-level r, mean item kappa and MAE under full, masked and partial context, with 95% CIs."""
    t = pd.read_csv(os.path.join(results, "table2_scale_level.csv"))
    conds = ["full", "masked", "partial"]
    if not set(conds) <= set(t.condition):
        print("Fig. 4 skipped: table2_scale_level.csv has no masked/partial rows")
        return
    mk = {"HAM-D": "^", "MADRS": "s", "HAM-A": "D"}; cols = {"HAM-D": ORANGE, "MADRS": BLUE, "HAM-A": NAVY}
    spec = [("pearson_r", "r_lo", "r_hi", "Pearson r, total scores"),
            ("mean_item_kappa", "mean_item_kappa_lo", "mean_item_kappa_hi", "Mean item-level weighted κ"),
            ("mae", "mae_lo", "mae_hi", "MAE of total score (points)")]
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM))
    for j, (ax, (v, lo, hi, lab)) in enumerate(zip(axes, spec)):
        for k, name in enumerate(mk):
            d = t[t.instrument == name].set_index("condition").loc[conds]
            xs = [c + (k - 1) * 0.16 for c in range(3)]
            ax.errorbar(xs, d[v], yerr=[d[v] - d[lo], d[hi] - d[v]], marker=mk[name], ms=4, lw=0.9, elinewidth=0.6,
                        capsize=1.5, color=cols[name], mec="black", mew=0.3, label=f"{name} (n = {int(d.n.iloc[0])})")
            if v == "mae":
                for x, m in zip(xs, d.mean_predictor_mae):
                    ax.plot([x - 0.07, x + 0.07], [m, m], color=cols[name], lw=1.2, ls=(0, (1, 1)))
        if v != "mae":
            ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks(range(3)); ax.set_xticklabels([c.capitalize() for c in conds]); ax.set_xlim(-0.45, 2.45)
        ax.set_xlabel("Context"); ax.set_ylabel(lab)
        panel_label(ax, "abc"[j], x=-0.14)
    axes[0].legend(frameon=False, fontsize=6.3, loc="lower left")
    h = plt.Line2D([], [], color=GREY, lw=1.2, ls=(0, (1, 1)), label="MAE of mean predictor")
    axes[2].legend(handles=[h], frameon=False, fontsize=6.3, loc="upper left")
    axes[2].set_ylim(0, axes[2].get_ylim()[1] * 1.12)
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig4_context")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(here, "..", "results", "study_model"))
    ap.add_argument("--long", default=os.path.join(here, "..", "data", "study_item_scores.csv"))
    ap.add_argument("--out", default=here)
    args = ap.parse_args()
    OUT = args.out
    fig1(args.results); fig2(args.results, args.long); fig3(args.results); fig4(args.results)
