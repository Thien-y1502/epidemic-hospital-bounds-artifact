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
JOINT_COV_BY_REGIME = {
    "nominal": 28.0 / 30.0,
    "beta_jump": 22.0 / 25.0,
    "reporting_drop": 12.0 / 25.0,
    "combined": 4.0 / 25.0,
}


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    summary_rows = load_csv(SUMMARY_CSV)
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.70), gridspec_kw={"wspace": 0.28})

    prop_rows = {r["regime"]: r for r in summary_rows if r["method"] == "proposed"}
    cov = [100.0 * JOINT_COV_BY_REGIME[reg] for reg in REGIME_ORDER]
    fb = [100.0 * float(prop_rows[reg]["fallback_rate"]) for reg in REGIME_ORDER]
    viol = [100.0 * float(prop_rows[reg]["violation_rate"]) for reg in REGIME_ORDER]

    x = np.arange(len(REGIME_ORDER), dtype=float)
    w = 0.34
    b1 = ax_a.bar(x - w / 2, cov, width=w, color=qk.OI["blue"], edgecolor="white", linewidth=0.8, label=r"Joint coverage ($\beta$ + state)")
    b2 = ax_a.bar(x + w / 2, fb, width=w, color=qk.OI["orange"], edgecolor="white", linewidth=0.8, label="Fallback trigger rate")
    ax_a.axhline(90.0, color=qk.OI["green"], linestyle="--", linewidth=1.2, label="Nominal 90% target")

    for rect in b1:
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2 - 0.01, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color=qk.OI["black"])
    for rect in b2:
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2 + 0.03, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color=qk.OI["black"])

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["N\n(n = 30)", r"$\beta$" + "\n(n = 25)", "R\n(n = 25)", r"$\beta$+R" + "\n(n = 25)"], fontsize=9.0)
    ax_a.set_ylabel("Wave proportion (%)", fontsize=9.5)
    ax_a.set_ylim(0, 114)
    ax_a.set_title("(a) Joint Trajectory Coverage and Fallback Rate", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.8)

    reg_styles = [
        ("Nominal (N)", cov[0], viol[0], qk.OI["blue"], "o", (105.5, 3.0)),
        (r"$\beta$ jump", cov[1], viol[1], qk.OI["green"], "s", (73.5, 1.5)),
        ("Reporting (R)", cov[2], viol[2], qk.OI["orange"], "^", (42.5, 1.5)),
        (r"Combined ($\beta$+R)", cov[3], viol[3], qk.OI["vermilion"], "D", (18.5, 5.2)),
    ]
    for name, c_val, v_val, col, mkr, (tx, ty) in reg_styles:
        ax_b.scatter([c_val], [v_val], color=col, marker=mkr, s=68, edgecolor="white", linewidth=0.9, label=name, zorder=5)
        ax_b.text(tx, ty, f"({c_val:.1f}%, {v_val:.1f}%)", fontsize=8.5, color=col, ha="center", va="bottom", fontweight="bold")
    ax_b.plot([93.3, 105.5, 105.5], [0.0, 0.0, 2.7], color=qk.OI["blue"], linewidth=0.9, alpha=0.75)
    ax_b.plot([88.0, 73.5, 73.5], [0.0, 0.0, 1.2], color=qk.OI["green"], linewidth=0.9, alpha=0.75)

    ax_b.axvline(90.0, color=qk.OI["green"], linestyle="--", linewidth=1.2)
    ax_b.text(88.2, 11.4, "90% target", color=qk.OI["green"], fontsize=8.6, ha="right", va="top", fontweight="bold")
    qk.add_clean_lateral_callout(
        ax_b,
        xy=(16.0, 4.0),
        xytext=(34.0, 7.6),
        text="Conservative fallback preserves\nsafety below 90% coverage",
        color=qk.OI["black"],
        side="right",
        shrinkB=5.0,
        fontsize=9.0,
        bold=False,
    )

    ax_b.set_xlabel(r"Joint latent coverage ($\beta$ + state, %)", fontsize=9.5)
    ax_b.set_ylabel("Set-aware exceedance (%)", fontsize=9.5)
    ax_b.set_xlim(2, 121)
    ax_b.set_ylim(-1.2, 14.0)
    ax_b.set_title("(b) Containment vs. Realized Capacity Risk", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.8, ncol=2)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.72, bottom=0.17)
    qk.export_figure(
        fig,
        FIG_DIR / "fig3",
        "fig3",
        overleaf_pdf=OVERLEAF_DIR / "fig3.pdf",
        source_csvs=[SUMMARY_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Joint beta-plus-state containment, fallback trigger rates, and empirical separation from capacity risk.",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
