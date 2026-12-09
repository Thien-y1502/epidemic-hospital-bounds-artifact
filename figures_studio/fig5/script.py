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
REAL_CSV = EXP_DIR / "real_influenza_split_summary.csv"


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    real_rows = load_csv(REAL_CSV)
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.45), gridspec_kw={"wspace": 0.25, "width_ratios": [1.22, 1.0]})

    panel_a = [r for r in real_rows if r["panel"] == "A"]
    grp_colors = {
        "Development": qk.OI["blue"],
        "Validation": qk.OI["orange"],
        "Confirmatory": qk.OI["green"],
    }
    seasons = [r["season_or_partition"] for r in panel_a]
    n_waves = [int(r["n_waves"]) for r in panel_a]
    groups = [r["group"] for r in panel_a]

    x_pos = np.arange(len(seasons), dtype=float)
    seen = set()
    for idx, (s, nw, grp) in enumerate(zip(seasons, n_waves, groups)):
        lbl = grp if grp not in seen else None
        seen.add(grp)
        ax_a.bar(
            idx,
            nw,
            width=0.66,
            color=grp_colors[grp],
            edgecolor="white",
            linewidth=1.0,
            label=lbl,
            zorder=3,
        )
        ax_a.text(idx, nw + 0.35, f"n={nw}", ha="center", va="bottom", color=qk.OI["black"], fontsize=8.5, fontweight="bold")

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(["'" + s[2:] for s in seasons], fontsize=8.5)
    ax_a.set_yticks([0, 5, 10, 15])
    ax_a.set_ylabel("State\u2013season waves ($n$)", fontsize=9.5)
    ax_a.set_xlim(-0.6, len(seasons) - 0.4)
    ax_a.set_ylim(0, 16.5)
    ax_a.set_xlabel("Chronological season ('20\u2013'21 omitted)", fontsize=9.2)
    ax_a.set_title("(a) Locked Influenza Temporal Partition", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax_a, ncol=3, title_above=True, fontsize=8.5)

    panel_b = [r for r in real_rows if r["panel"] == "B"]
    parts = [r["season_or_partition"] for r in panel_b]
    epi_v = np.array([float(r["epiestim_rmse"]) for r in panel_b])
    epi_lo = epi_v - np.array([float(r["epiestim_ci_low"]) for r in panel_b])
    epi_hi = np.array([float(r["epiestim_ci_high"]) for r in panel_b]) - epi_v
    per_v = np.array([float(r["persist_rmse"]) for r in panel_b])
    per_lo = per_v - np.array([float(r["persist_ci_low"]) for r in panel_b])
    per_hi = np.array([float(r["persist_ci_high"]) for r in panel_b]) - per_v

    xb = np.arange(len(parts), dtype=float)
    wb = 0.32
    ax_b.bar(xb - wb / 2, epi_v, width=wb, color=qk.OI["blue"], edgecolor="white", linewidth=0.9, label="EpiEstim ridge")
    ax_b.errorbar(xb - wb / 2, epi_v, yerr=[epi_lo, epi_hi], fmt="none", ecolor=qk.OI["black"], elinewidth=1.2, capsize=3.5, zorder=5)
    ax_b.bar(xb + wb / 2, per_v, width=wb, color=qk.OI["slate"], edgecolor="white", linewidth=0.9, label="Persistence")
    ax_b.errorbar(xb + wb / 2, per_v, yerr=[per_lo, per_hi], fmt="none", ecolor=qk.OI["black"], elinewidth=1.2, capsize=3.5, zorder=5)

    for i in range(len(parts)):
        ax_b.text(xb[i] - wb / 2, epi_v[i] + epi_hi[i] + 0.04, f"{epi_v[i]:.3f}", ha="center", va="bottom", fontsize=8.6, color=qk.OI["blue"], fontweight="bold")
        ax_b.text(xb[i] + wb / 2, per_v[i] + per_hi[i] + 0.04, f"{per_v[i]:.3f}", ha="center", va="bottom", fontsize=8.6, color=qk.OI["slate"], fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["Development\n(60 waves)", "Validation\n(13 waves)"], fontsize=9.0)
    ax_b.set_ylabel("Two-week hospitalization rate RMSE", fontsize=9.5)
    ax_b.set_ylim(0, 1.90)
    ax_b.set_title("(b) Forecast Calibration (95% Bootstrap CI)", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax_b, ncol=2, title_above=True, fontsize=8.5)

    fig.subplots_adjust(left=0.072, right=0.985, top=0.78, bottom=0.18)
    qk.export_figure(
        fig,
        FIG_DIR / "fig5",
        "fig5",
        overleaf_pdf=OVERLEAF_DIR / "fig5.pdf",
        source_csvs=[REAL_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="CDC/Delphi influenza temporal partition and two-week forecast RMSE comparison (confirmatory partition unopened).",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
