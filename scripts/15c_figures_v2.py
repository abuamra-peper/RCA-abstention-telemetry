"""Publication figures for Paper 1 (v2.0, 18 Dec 2026: larger fonts, estimator labelled EAC as in the paper; data and plotting logic unchanged from v1.0). Reads existing result CSVs only; no model, no cost.

Inputs (all produced earlier):
  results/claude/v12_descriptive/risk_coverage_curves_4cond.csv   (scripts/14)
  results/claude/v12_descriptive/bs_k1_rc_by_tool_calls.csv       (scripts/14)
  results/claude/h3_h4/h4_by_condition.csv                        (scripts/12 v1.1)
Outputs: results/figures/fig1_architecture.(pdf|png), fig2_risk_coverage.*, fig3_tool_calls.*, fig4_crc_by_condition.*

Usage: python scripts/15_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "claude"
OUT = ROOT / "results" / "figures_v2"
OUT.mkdir(parents=True, exist_ok=True)

# Categorical slots 1-4 in fixed order (validated: CVD and normal-vision checks pass; contrast WARN
# relieved by direct labels / line styles, so identity never rests on colour alone).
C = {"C2": "#257de0", "raw_conf": "#f47230", "rule_label": "#00b894", "baseline_margin": "#f2a600"}
LS = {"C2": "-", "raw_conf": "--", "rule_label": "-.", "baseline_margin": ":"}
NAMES = {"C2": "EAC (evidence-aware)", "raw_conf": "Raw verbalised confidence",
         "rule_label": "Rule-based evidence label", "baseline_margin": "Baseline score margin"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.set_axis_off()
    ax.set_xlim(0, 106)
    ax.set_ylim(-6, 37)
    boxes = [
        (1, 14, 16, 10, "RCAEval case\n(blind task view)"),
        (22, 14, 16, 10, "TIP degradation\n(seeded mask)"),
        (43, 14, 18, 10, "LLM agent\n(read-only tools)"),
        (66, 14, 17, 10, "Score s\nκ | EAC | EAC+"),
        (88, 14, 17, 10, "Threshold τ̂\nCRC / LTT"),
    ]
    for x, y, w, h, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="#f4f8fe", ec="#257de0", lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10.5, color=INK)
    for x0, x1 in ((17.8, 21.2), (38.8, 42.2), (61.8, 65.2), (83.8, 87.2)):
        ax.annotate("", xy=(x1, 19), xytext=(x0, 19), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.text(52, 10.5, "submit: ranking,\nconfidence κ (0–100),\nmissing evidence",
            ha="center", va="top", fontsize=9.2, color=INK2)
    ax.text(74.5, 10.5, "coverage features,\nbaseline agreement,\ntrace (EAC+)",
            ha="center", va="top", fontsize=9.2, color=INK2)
    ax.text(96.5, 10.5, "fitted on calibration\ncases only:\nanswer or abstain", ha="center", va="top",
            fontsize=9.2, color=INK2)
    ax.add_patch(FancyBboxPatch((0.5, 29), 40, 6, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#fff5ee", ec="#f47230", lw=0.9, ls="--"))
    ax.text(20.5, 32, "Hidden: labels and masks (never in the view)", ha="center", va="center", fontsize=9.5,
            color=INK)
    ax.add_patch(FancyBboxPatch((41.5, 12.3), 21, 13.4, boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc="none", ec=INK2, lw=0.7, ls=":"))
    ax.text(52, 27, "agent boundary", ha="center", fontsize=9.5, color=INK2)
    save(fig, "fig1_architecture")


def fig2():
    cr = pd.read_csv(RES / "v12_descriptive" / "risk_coverage_curves_4cond.csv")
    cols = [c for c in cr.columns if c.startswith("r")]
    grid = np.linspace(0.01, 1.0, len(cols))
    panels = [("pooled", "(a) Pooled, 4 conditions"), ("full", "(b) full"), ("bs_k1_other", "(c) bs_k1_other"),
              ("no_telemetry", "(d) no_telemetry"), ("bs_k1_rc", "(e) bs_k1_rc (causal service dark)")]
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
    axes = axs.ravel()
    for ax, (cond, title) in zip(axes, panels):
        for s in ["C2", "raw_conf", "rule_label", "baseline_margin"]:
            row = cr[(cr["score"] == s) & (cr["condition"] == cond)]
            ax.plot(grid, row[cols].to_numpy()[0], color=C[s], ls=LS[s], lw=2.2 if s == "C2" else 1.7,
                    label=NAMES[s])
        ax.set_title(title, fontsize=11.5, color=INK, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    for ax in axs[1]:
        ax.set_xlabel("Coverage")
    axs[1, 1].tick_params(labelbottom=True)
    for ax in axs[:, 0]:
        ax.set_ylabel("Selective risk")
    h, lab = axes[0].get_legend_handles_labels()
    axes[5].set_axis_off()
    axes[5].legend(h, lab, loc="center", fontsize=11, title="Score", title_fontsize=11)
    axes[5].text(0.5, 0.05, "Mean over 100 test halves;\n162 cases × 4 conditions per half.\nLower is better.",
                 ha="center", va="bottom", fontsize=9.5, color=INK2, transform=axes[5].transAxes)
    fig.tight_layout()
    save(fig, "fig2_risk_coverage")


def fig3():
    t = pd.read_csv(RES / "v12_descriptive" / "bs_k1_rc_by_tool_calls.csv")
    bins = list(dict.fromkeys(t["tool_bin"]))
    x = np.arange(len(bins))
    rc = {1: ("#257de0", "-", "o", "Repetition 1 (324 runs)"), 2: ("#f47230", "--", "s", "Repetition 2 (165 runs)")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
    for rep, (col, ls, mk, lab) in rc.items():
        d = t[t["rep"] == rep].set_index("tool_bin").reindex(bins)
        a.plot(x, d["AC1"], color=col, ls=ls, marker=mk, ms=5, lw=1.8, label=lab)
        b.plot(x, d["mean_conf"], color=col, ls=ls, marker=mk, ms=5, lw=1.8, label=lab)
        if rep == 1:
            for i, n in enumerate(d["n"]):
                a.text(x[i], -0.075, f"n={int(n)}", ha="center", fontsize=8.8, color=INK2)
    a.set_title("(a) Accuracy (AC@1)", loc="left", fontsize=12.2)
    b.set_title("(b) Mean verbalised confidence", loc="left", fontsize=12.2)
    for ax in (a, b):
        ax.set_xticks(x, bins)
        ax.set_xlabel("Tool calls in the investigation")
        ax.set_ylim(-0.1 if ax is a else 0, 1)
    a.legend(fontsize=10.1, loc="upper left")
    fig.text(0.5, -0.06, "Condition bs_k1_rc (root-cause service dark). n under panel (a) = repetition-1 runs per bin.",
             ha="center", fontsize=10.1, color=INK2)
    fig.tight_layout()
    save(fig, "fig3_tool_calls")


def fig4():
    h = pd.read_csv(RES / "h3_h4" / "h4_by_condition.csv")
    h = h[h["method"] == "CRC_C2"]
    conds = ["full", "bs_k1_other", "no_telemetry", "bs_k1_rc"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    seg = [("answered, correct", "#257de0"), ("answered, wrong", "#f47230"), ("abstained", "#d9d9d9")]
    for ax, alpha in zip(axes, (0.10, 0.20)):
        d = h[np.isclose(h["alpha"], alpha)].set_index("condition").reindex(conds)
        aw = d["mean_answered_and_wrong"].to_numpy()
        cov = d["mean_coverage"].to_numpy()
        parts = [cov - aw, aw, 1 - cov]
        left = np.zeros(len(conds))
        for (lab, col), v in zip(seg, parts):
            ax.barh(conds, v, left=left, color=col, edgecolor="white", linewidth=2, height=0.6, label=lab)
            left += v
        for i, (w, c) in enumerate(zip(aw, cov)):
            ax.text(c + 0.015, i, f"{w:.2f}", ha="left", va="center", fontsize=10.1, color=INK)
        ax.axvline(alpha, color=INK, lw=0.8, ls=":")
        ax.set_title(f"α = {alpha:.2f}", loc="left", fontsize=12.2)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of test runs")
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=10.8)
    fig.text(0.5, -0.16, "Registered CRC_EAC thresholds; mean over 100 test halves. Dotted line = α. "
             "Label = answered-and-wrong rate.", ha="center", fontsize=10.1, color=INK2)
    fig.tight_layout()
    save(fig, "fig4_crc_by_condition")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("figures written to", OUT)
