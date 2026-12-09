from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import q1_figure_kit as qk  # noqa: E402

EXP_DIR = PAPER_DIR / "experiments" / "results"
FIG_DIR = PAPER_DIR / "figures_studio"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"
SUMMARY_CSV = EXP_DIR / "SOURCE_confirmatory_summary.csv"

REGIME_ORDER = ["nominal", "beta_jump", "reporting_drop", "combined"]
REGIME_LABELS = [
    "Nominal\n(n = 30)",
    r"$\beta$ Jump" + "\n(n = 25)",
    "Reporting\nDrop (n = 25)",
    "Combined\nShift (n = 25)",
]


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    summary_rows = load_csv(SUMMARY_CSV)
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.85), gridspec_kw={"wspace": 0.28})

    by_rm = {(r["regime"], r["method"]): r for r in summary_rows}
    methods_a = [
        ("proposed", "Set-aware", qk.OI["blue"], "o"),
        ("point_mpc", "Point control", qk.OI["slate"], "s"),
        ("epiestim_core", "EpiEstim core", qk.OI["vermilion"], "^"),
        ("oracle", "Oracle (truth)", qk.OI["green"], "D"),
    ]
    x = np.arange(len(REGIME_ORDER), dtype=float)
    offsets = [-0.21, -0.07, 0.07, 0.21]

    for (m_key, label, col, marker), off in zip(methods_a, offsets):
        pts, err_lo, err_hi = [], [], []
        for reg in REGIME_ORDER:
            r = by_rm[(reg, m_key)]
            p = float(r["violation_rate"])
            lo = max(0.0, float(r["violation_wilson95_low"]))
            hi = min(1.0, float(r["violation_wilson95_high"]))
            pts.append(100.0 * p)
            err_lo.append(100.0 * max(0.0, p - lo))
            err_hi.append(100.0 * max(0.0, hi - p))
        ax_a.errorbar(
            x + off,
            pts,
            yerr=[err_lo, err_hi],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=1.25,
            capsize=3.0,
            markersize=5.8,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=label,
            zorder=4,
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(REGIME_LABELS, fontsize=8.8)
    ax_a.set_ylabel("Capacity exceedance (%)", fontsize=9.5)
    ax_a.set_ylim(-5, 96)
    ax_a.set_title("(a) Held-Out Exceedance Rates (95% Wilson CI)", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.add_clean_lateral_callout(
        ax_a,
        xy=(3 + offsets[0], 21.8),
        xytext=(2.32, 62.0),
        text="Set-aware: 0/30, 0/25,\n0/25; 1/25 (4.0%) comb.",
        color=qk.OI["blue"],
        side="left",
        shrinkB=4.0,
        fontsize=9.0,
        bold=False,
    )

    methods_b = [
        ("proposed", "Set-aware", qk.OI["blue"], "o", "-"),
        ("point_mpc", "Point control", qk.OI["slate"], "s", "--"),
        ("epiestim_core", "EpiEstim core", qk.OI["vermilion"], "^", ":"),
        ("oracle", "Oracle (truth)", qk.OI["green"], "D", "-."),
        ("always_max", "Always max", qk.OI["purple"], "v", (0, (3, 1, 1, 1))),
    ]
    for m_key, label, col, marker, ls in methods_b:
        costs, viols = [], []
        for reg in REGIME_ORDER:
            r = by_rm[(reg, m_key)]
            costs.append(float(r["mean_cost"]))
            viols.append(100.0 * float(r["violation_rate"]))
        ax_b.plot(
            costs,
            viols,
            linestyle=ls,
            linewidth=1.15,
            color=col,
            marker=marker,
            markersize=5.6,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=label,
            zorder=4 if m_key == "proposed" else 3,
        )
        if m_key == "proposed":
            reg_offsets = [(0.65, 5.2), (-1.35, 4.8), (0.95, 5.2), (-0.85, 5.4)]
            for idx_r, ((dx, dy), cx, cy) in enumerate(zip(reg_offsets, costs, viols), 1):
                ax_b.text(cx + dx, cy + dy, str(idx_r), fontsize=8.8, fontweight="bold", color=col, ha="center", va="center")

    ax_b.text(
        0.97,
        0.96,
        "1: Nominal   2: $\\beta$ jump\n3: Report drop   4: Combined",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=qk.OI["black"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
    )

    qk.add_clean_lateral_callout(
        ax_b,
        xy=(17.85, 0.0),
        xytext=(16.5, 23.0),
        text="Always max\n(17.85 d, 0%)",
        color=qk.OI["purple"],
        side="left",
        shrinkB=5.0,
        fontsize=9.0,
        bold=False,
    )
    qk.add_clean_lateral_callout(
        ax_b,
        xy=(0.17, 72.0),
        xytext=(4.6, 56.0),
        text="Combined shift (4):\npoint & EpiEstim 72%",
        color=qk.OI["vermilion"],
        side="right",
        shrinkB=5.0,
        fontsize=9.0,
        bold=False,
    )

    ax_b.set_xlabel("Mean intervention cost (action-days)", fontsize=9.5)
    ax_b.set_ylabel("Capacity exceedance (%)", fontsize=9.5)
    ax_b.set_xlim(-0.8, 19.2)
    ax_b.set_ylim(-5, 92)
    ax_b.set_title("(b) Safety\u2013Cost Trade-Off (Regimes 1\u20134)", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.81, bottom=0.18)
    qk.place_top_legend(fig, ncol=5, y=1.01, fontsize=8.8)
    qk.export_figure(
        fig,
        FIG_DIR / "fig2",
        "fig2",
        overleaf_pdf=OVERLEAF_DIR / "fig2.pdf",
        source_csvs=[SUMMARY_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Capacity exceedance with 95% Wilson intervals and safety-cost trade-off across 105 synthetic waves.",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
