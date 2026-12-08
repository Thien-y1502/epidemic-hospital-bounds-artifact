from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import q1_figure_kit as qk  # noqa: E402

EXP_DIR = PAPER_DIR / "experiments" / "results"
FIG_DIR = PAPER_DIR / "figures_studio"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"

SUMMARY_CSV = EXP_DIR / "SOURCE_confirmatory_summary.csv"
ROWS_CSV = EXP_DIR / "SOURCE_confirmatory_method_rows.csv"
DIAG_CSV = EXP_DIR / "SOURCE_confirmatory_diagnostics.csv"
REAL_CSV = EXP_DIR / "real_influenza_split_summary.csv"

REGIME_ORDER = ["nominal", "beta_jump", "reporting_drop", "combined"]
JOINT_COV_BY_REGIME = {
    "nominal": 28.0 / 30.0,
    "beta_jump": 22.0 / 25.0,
    "reporting_drop": 12.0 / 25.0,
    "combined": 4.0 / 25.0,
}
REGIME_LABELS = [
    "Nominal\n(n = 30)",
    r"$\beta$ Jump" + "\n(n = 25)",
    "Reporting\nDrop (n = 25)",
    "Combined\nShift (n = 25)",
]
REGIME_SHORT = ["Nominal", r"$\beta$ jump", "Reporting", "Combined"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_fig2(summary_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.35), gridspec_kw={"wspace": 0.28})

    by_rm = {(r["regime"], r["method"]): r for r in summary_rows}
    methods_a = [
        ("proposed", "Set-aware", qk.OI["blue"], "o"),
        ("point_mpc", "Point control", qk.OI["orange"], "s"),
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
    ax_a.set_ylim(-4, 96)
    ax_a.set_title("(a) Held-Out Exceedance Rates (95% Wilson CI)", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=8.6)
    qk.ortho_callout(
        ax_a,
        "Set-aware: 0/30, 0/25, 0/25;\n1/25 (4.0%) combined",
        xy=(3 + offsets[0], 4.0),
        xytext=(1.75, 56.0),
        color=qk.OI["blue"],
        mode="vh",
        fontsize=8.6,
        bold=False,
    )

    # Panel (b): Safety-cost trade-off across regimes
    methods_b = [
        ("proposed", "Set-aware", qk.OI["blue"], "o", "-"),
        ("point_mpc", "Point control", qk.OI["orange"], "s", "--"),
        ("epiestim_core", "EpiEstim core", qk.OI["vermilion"], "^", ":"),
        ("oracle", "Oracle", qk.OI["green"], "D", "-."),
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
            reg_offsets = [(0.55, 5.2), (-1.45, 5.5), (0.35, -3.5), (-1.15, 10.5)]
            # Wait: keep all 1-4 labels strictly above y=0 so none touch bottom spine!
            reg_offsets = [(0.65, 5.0), (-1.35, 4.5), (0.95, 5.2), (-1.15, 10.5)]
            for idx_r, ((dx, dy), cx, cy) in enumerate(zip(reg_offsets, costs, viols), 1):
                ax_b.text(cx + dx, cy + dy, str(idx_r), fontsize=8.8, fontweight="bold", color=col, ha="center", va="center")

    qk.ortho_callout(
        ax_b,
        "Always max\n(17.85 d, 0%)",
        xy=(17.85, 0.0),
        xytext=(14.4, 21.0),
        color=qk.OI["purple"],
        mode="hv",
        fontsize=8.5,
        bold=False,
    )
    qk.ortho_callout(
        ax_b,
        "Combined shift (4):\npoint & EpiEstim 72%",
        xy=(0.17, 72.0),
        xytext=(6.4, 76.0),
        color=qk.OI["vermilion"],
        mode="hv",
        fontsize=8.5,
        bold=False,
    )

    ax_b.set_xlabel("Mean intervention cost (action-days)", fontsize=9.5)
    ax_b.set_ylabel("Capacity exceedance (%)", fontsize=9.5)
    ax_b.set_xlim(-0.8, 19.2)
    ax_b.set_ylim(-5, 92)
    ax_b.set_title("(b) Safety\u2013Cost Trade-Off (Regimes 1\u20134)", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.5)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.19)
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


def build_fig3(summary_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.28})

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
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=8.5)

    # Panel (b): Coverage vs exceedance separation
    reg_styles = [
        ("Nominal (N)", cov[0], viol[0], qk.OI["blue"], "o", (93.3, 3.1)),
        (r"$\beta$ jump", cov[1], viol[1], qk.OI["green"], "s", (76.0, 1.3)),
        ("Reporting (R)", cov[2], viol[2], qk.OI["orange"], "^", (42.5, 1.3)),
        (r"Combined ($\beta$+R)", cov[3], viol[3], qk.OI["vermilion"], "D", (18.5, 5.1)),
    ]
    for name, c_val, v_val, col, mkr, (tx, ty) in reg_styles:
        ax_b.scatter([c_val], [v_val], color=col, marker=mkr, s=68, edgecolor="white", linewidth=0.9, label=name, zorder=5)
        ax_b.text(tx, ty, f"({c_val:.1f}%, {v_val:.1f}%)", fontsize=8.5, color=col, ha="center", va="bottom", fontweight="bold")
    ax_b.plot([93.3, 93.3], [0.6, 2.9], color=qk.OI["blue"], linewidth=0.9, alpha=0.75)

    ax_b.axvline(90.0, color=qk.OI["green"], linestyle="--", linewidth=1.2)
    ax_b.text(88.2, 11.4, "90% target", color=qk.OI["green"], fontsize=8.6, ha="right", va="top", fontweight="bold")
    qk.ortho_callout(
        ax_b,
        "Conservative fallback preserves\nsafety below 90% coverage",
        xy=(16.0, 4.0),
        xytext=(61.5, 7.6),
        color=qk.OI["black"],
        mode="vh",
        fontsize=8.5,
        bold=False,
    )

    ax_b.set_xlabel(r"Joint latent coverage ($\beta$ + state, %)", fontsize=9.5)
    ax_b.set_ylabel("Set-aware exceedance (%)", fontsize=9.5)
    ax_b.set_xlim(2, 112)
    ax_b.set_ylim(-1.2, 16.0)
    ax_b.set_title("(b) Containment vs. Realized Capacity Risk", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.5, ncol=2)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.19)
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


def build_fig4(method_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.30), gridspec_kw={"wspace": 0.27})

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
    ax_a.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.5)

    # Panel (b): Nominal intervention cost ECDFs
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
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.91, 0.03), frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.5)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.17)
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


def build_fig5(real_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.10), gridspec_kw={"wspace": 0.25, "width_ratios": [1.22, 1.0]})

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
        ax_a.barh(
            0.0,
            1.0,
            left=idx - 0.5,
            height=0.55,
            color=grp_colors[grp],
            edgecolor="white",
            linewidth=1.5,
            label=lbl,
        )
        short_s = "'" + s[2:]
        ax_a.text(idx, 0.05, short_s, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax_a.text(idx, -0.11, f"n = {nw}", ha="center", va="center", color="white", fontsize=8.5)

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(["'" + s[2:] for s in seasons], fontsize=8.5)
    ax_a.set_yticks([])
    ax_a.set_xlim(-0.55, len(seasons) - 0.45)
    ax_a.set_ylim(-0.48, 0.65)
    ax_a.set_xlabel("Chronological season (one partition per state\u2013season wave)", fontsize=9.2)
    ax_a.set_title("(a) Locked Influenza Temporal Partition", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=8.5)

    # Panel (b): Development & validation RMSE with 95% wave-bootstrap intervals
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
    ax_b.set_ylabel("Two-week hospitalization RMSE", fontsize=9.5)
    ax_b.set_ylim(0, 2.08)
    ax_b.set_title("(b) Forecast Calibration (95% Bootstrap CI)", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=8.5)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.20)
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


def main() -> None:
    summary_rows = load_csv(SUMMARY_CSV)
    method_rows = load_csv(ROWS_CSV)
    real_rows = load_csv(REAL_CSV)
    build_fig2(summary_rows)
    build_fig3(summary_rows)
    build_fig4(method_rows)
    build_fig5(real_rows)
    print("Generated fig2..fig5 for 35_J44 cleanly.")


if __name__ == "__main__":
    main()
