"""Publication figures for Paper 1 (v1.0, 2 Dec 2026). Reads existing result CSVs only; no model, no cost.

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
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Categorical slots 1-4 in fixed order (validated: CVD and normal-vision checks pass; contrast WARN
# relieved by direct labels / line styles, so identity never rests on colour alone).
C = {"C2": "#257de0", "raw_conf": "#f47230", "rule_label": "#00b894", "baseline_margin": "#f2a600"}
LS = {"C2": "-", "raw_conf": "--", "rule_label": "-.", "baseline_margin": ":"}
NAMES = {"C2": "C2 (evidence-aware)", "raw_conf": "Raw verbalised confidence",
         "rule_label": "Rule-based evidence label", "baseline_margin": "Baseline score margin"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(9.0, 3.0))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 36)
    boxes = [
        (1, 14, 15, 10, "RCAEval case\n(blind task view)"),
        (20, 14, 15, 10, "TIP degradation\n(seeded mask)"),
        (39, 14, 17, 10, "LLM agent\nread-only MCP tools"),
        (60, 14, 17, 10, "Score s\nraw κ | C2 | C2+"),
        (81, 14, 18, 10, "Threshold τ̂\nCRC / LTT"),
    ]
    for x, y, w, h, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="#f4f8fe", ec="#257de0", lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5, color=INK)
    for x0, x1 in ((16.6, 19.4), (35.6, 38.4), (56.6, 59.4), (77.6, 80.4)):
        ax.annotate("", xy=(x1, 19), xytext=(x0, 19), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.text(47.5, 11.2, "submit: ranking,\nconfidence κ (0–100),\nmissing_evidence",
            ha="center", va="top", fontsize=6.5, color=INK2)
    ax.text(68.5, 11.2, "coverage features,\nbaseline agreement,\ninvestigation trace (C2+)",
            ha="center", va="top", fontsize=6.5, color=INK2)
    ax.text(90, 11.2, "fitted on calibration\ncases only:\nanswer or abstain", ha="center", va="top",
            fontsize=6.5, color=INK2)
    # hidden information, outside the agent boundary
    ax.add_patch(FancyBboxPatch((1, 28), 36, 6, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#fff5ee", ec="#f47230", lw=0.9, ls="--"))
    ax.text(19, 31, "Hidden: labels and masks (never in the view)", ha="center", va="center", fontsize=6.8,
            color=INK)
    ax.add_patch(FancyBboxPatch((38, 12.5), 19.5, 13, boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc="none", ec=INK2, lw=0.7, ls=":"))
    ax.text(47.7, 26.6, "agent boundary", ha="center", fontsize=7, color=INK2)
    save(fig, "fig1_architecture")


def fig2():
    cr = pd.read_csv(RES / "v12_descriptive" / "risk_coverage_curves_4cond.csv")
    cols = [c for c in cr.columns if c.startswith("r")]
    grid = np.linspace(0.01, 1.0, len(cols))
    panels = [("pooled", "Pooled (4 conditions)"), ("full", "full"), ("bs_k1_other", "bs_k1_other"),
              ("no_telemetry", "no_telemetry"), ("bs_k1_rc", "bs_k1_rc (causal service dark)")]
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8), sharex=True)
    for ax, (cond, title) in zip(axes, panels):
        for s in ["C2", "raw_conf", "rule_label", "baseline_margin"]:
            row = cr[(cr["score"] == s) & (cr["condition"] == cond)]
            ax.plot(grid, row[cols].to_numpy()[0], color=C[s], ls=LS[s], lw=2 if s == "C2" else 1.5,
                    label=NAMES[s])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Coverage")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes[0].set_ylabel("Selective risk (error among answered)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), fontsize=8)
    fig.text(0.5, -0.2, "Mean over 100 test halves; 162 cases × 4 conditions per half. Lower is better.",
             ha="center", fontsize=7.5, color=INK2)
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
                a.text(x[i], -0.075, f"n={int(n)}", ha="center", fontsize=6.5, color=INK2)
    a.set_title("(a) Accuracy (AC@1)", loc="left", fontsize=9)
    b.set_title("(b) Mean verbalised confidence", loc="left", fontsize=9)
    for ax in (a, b):
        ax.set_xticks(x, bins)
        ax.set_xlabel("Tool calls in the investigation")
        ax.set_ylim(-0.1 if ax is a else 0, 1)
    a.legend(fontsize=7.5, loc="upper left")
    fig.text(0.5, -0.06, "Condition bs_k1_rc (root-cause service dark). n under panel (a) = repetition-1 runs per bin.",
             ha="center", fontsize=7.5, color=INK2)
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
            ax.text(c + 0.015, i, f"{w:.2f}", ha="left", va="center", fontsize=7.5, color=INK)
        ax.axvline(alpha, color=INK, lw=0.8, ls=":")
        ax.set_title(f"α = {alpha:.2f}", loc="left", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of test runs")
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    fig.text(0.5, -0.16, "Registered CRC_C2 thresholds; mean over 100 test halves. Dotted line = α. "
             "Label = answered-and-wrong rate.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig4_crc_by_condition")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("figures written to", OUT)
