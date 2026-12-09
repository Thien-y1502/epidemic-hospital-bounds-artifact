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
ROWS_CSV = EXP_DIR / "SOURCE_confirmatory_method_rows.csv"

REGIME_ORDER = ["nominal", "beta_jump", "reporting_drop", "combined"]
REGIME_SHORT = ["Nominal", r"$\beta$ jump", "Reporting", "Combined"]


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    method_rows = load_csv(ROWS_CSV)
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.80), gridspec_kw={"wspace": 0.27})

    rng = np.random.default_rng(42)
    methods_a = [
        ("proposed", "Set-aware", qk.OI["blue"], -0.22, "o"),
        ("point_mpc", "Point control", qk.OI["orange"], 0.0, "s"),
        ("epiestim_core", "EpiEstim core", qk.OI["vermilion"], 0.22, "^"),
    ]
    for m_key, label, col, off, marker in methods_a:
        all_x, all_y = [], []
        for idx_r, reg in enumerate(REGIME_ORDER):
            vals = np.array([float(r["control"]) for r in method_rows if r["regime"] == reg and r["method"] == m_key])
            jitter = rng.uniform(-0.065, 0.065, size=len(vals))
            all_x.extend(idx_r + off + jitter)
            all_y.extend(vals)
            med = float(np.median(vals))
            ax_a.hlines(med, idx_r + off - 0.085, idx_r + off + 0.085, color=qk.OI["black"], linewidth=1.8, zorder=5)
        ax_a.scatter(all_x, all_y, s=18, color=col, alpha=0.72, marker=marker, edgecolors="none", label=label, zorder=4)

    ax_a.axhline(0.85, color=qk.OI["purple"], linestyle="--", linewidth=1.0, label=r"$u_{\max} = 0.85$")
    ax_a.set_xticks(range(len(REGIME_ORDER)))
    ax_a.set_xticklabels(REGIME_SHORT, fontsize=9.0)
    ax_a.set_ylabel("Selected constant action u", fontsize=9.5)
    ax_a.set_ylim(-0.06, 1.15)
    ax_a.set_title("(a) Per-Wave Selected Actions (Black Bar: Median)", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.8)

    ecdf_methods = [
        ("proposed", "Set-aware (mean 11.31)", qk.OI["blue"], "-", 1.8),
        ("point_mpc", "Point control (mean 1.75)", qk.OI["orange"], "--", 1.5),
        ("epiestim_core", "EpiEstim core (mean 0.84)", qk.OI["vermilion"], ":", 1.6),
        ("oracle", "Oracle (mean 1.19)", qk.OI["green"], "-.", 1.4),
    ]
    for m_key, label, col, ls, lw in ecdf_methods:
        costs = np.sort([float(r["intervention_cost"]) for r in method_rows if r["regime"] == "nominal" and r["method"] == m_key])
        xs = np.concatenate([[0.0], costs, [18.5]])
        ys = np.concatenate([[0.0], np.arange(1, len(costs) + 1) / len(costs), [1.0]])
        ax_b.step(xs, ys, where="post", color=col, linestyle=ls, linewidth=lw, label=label, zorder=4)

    ax_b.axvline(17.85, color=qk.OI["purple"], linestyle=(0, (3, 1, 1, 1)), linewidth=1.35, label="Always max (17.85)")
    ax_b.set_xlabel("21-day intervention cost (action-days)", fontsize=9.5)
    ax_b.set_ylabel("Empirical CDF (n = 30 waves)", fontsize=9.5)
    ax_b.set_xlim(-0.5, 19.2)
    ax_b.set_ylim(-0.04, 1.06)
    ax_b.set_title("(b) Nominal Intervention Cost Distribution", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.6)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.68, bottom=0.16)
    qk.export_figure(
        fig,
        FIG_DIR / "fig4",
        "fig4",
        overleaf_pdf=OVERLEAF_DIR / "fig4.pdf",
        source_csvs=[ROWS_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Per-wave selected intervention levels across all 105 test waves and nominal 21-day cost ECDFs.",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
