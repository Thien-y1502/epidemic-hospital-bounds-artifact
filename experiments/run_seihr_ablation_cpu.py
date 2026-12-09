"""
CPU statistical audit & controlled SEIHR ablation for 35_J44_Epidemic_Hospital_Bounds.
1) Computes paired exact McNemar p-values and 95% paired bootstrap CIs from
   SOURCE_confirmatory_method_rows.csv (preserving all 105 frozen confirmatory waves).
2) Executes a controlled mechanistic SEIHR ablation (40 calibration + 120 test waves)
   isolating Envelope-Only vs Fallback-Only vs Full Set-Aware, m_x in {1.0, 1.25, 1.5},
   and discrete dt=1.0 vs sub-daily dt=0.1 ODE peak check.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
SOURCE_ROWS = RESULTS_DIR / "SOURCE_confirmatory_method_rows.csv"

SIGMA = 1.0 / 3.0
GAMMA = 1.0 / 5.0
P_HOSP = 0.055
ETA = 1.0 / 9.0
H_MAX = 2.0e-4
T_DECISION = 28
HORIZON = 21
U_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85], dtype=float)


def load_source_rows() -> List[Dict[str, str]]:
    with open(SOURCE_ROWS, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def paired_mcnemar_and_ci(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = 10000
) -> Dict[str, float]:
    """Exact two-sided McNemar p-value + paired bootstrap 95% CI on rate difference (a - b)."""
    # a = proposed, b = comparator (1 = violation, 0 = safe)
    n = len(a)
    n01 = int(np.sum((a == 0) & (b == 1)))  # proposed safe, baseline violated
    n10 = int(np.sum((a == 1) & (b == 0)))  # proposed violated, baseline safe
    disc = n01 + n10
    p_val = float(binomtest(n01, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    diff = float(np.mean(a) - np.mean(b))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = np.mean(a[idx] - b[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n": float(n),
        "rate_proposed": float(np.mean(a)),
        "rate_comp": float(np.mean(b)),
        "diff": diff,
        "diff_ci_lo": float(ci_lo),
        "diff_ci_hi": float(ci_hi),
        "n01_prop_safe_comp_viol": float(n01),
        "n10_prop_viol_comp_safe": float(n10),
        "mcnemar_p": p_val,
    }


def paired_cost_stats(
    rows: List[Dict[str, str]], rng: np.random.Generator, n_boot: int = 10000
) -> List[Dict[str, object]]:
    regimes = ["nominal", "beta_jump", "reporting_drop", "combined"]
    by_reg_wave: Dict[str, Dict[str, Dict[str, float]]] = {r: {} for r in regimes}
    for row in rows:
        reg = row["regime"]
        wid = row["wave_id"]
        by_reg_wave.setdefault(reg, {}).setdefault(wid, {})
        by_reg_wave[reg][wid][row["method"]] = {
            "cost": float(row["intervention_cost"]),
            "viol": int(row["violation"]),
            "fb": int(row["fallback"]),
        }

    out: List[Dict[str, object]] = []
    for reg in regimes:
        wids = sorted(by_reg_wave[reg].keys())
        prop_c = np.array([by_reg_wave[reg][w]["proposed"]["cost"] for w in wids])
        prop_v = np.array([by_reg_wave[reg][w]["proposed"]["viol"] for w in wids])
        for comp in ["point_mpc", "epiestim_core", "oracle", "always_max"]:
            comp_c = np.array([by_reg_wave[reg][w][comp]["cost"] for w in wids])
            comp_v = np.array([by_reg_wave[reg][w][comp]["viol"] for w in wids])
            diff_c = prop_c - comp_c
            idx = rng.integers(0, len(wids), size=(n_boot, len(wids)))
            b_mean = np.mean(diff_c[idx], axis=1)
            ci_lo, ci_hi = np.percentile(b_mean, [2.5, 97.5])
            b_prop_c = np.percentile(np.mean(prop_c[idx], axis=1), [2.5, 97.5])
            b_comp_c = np.percentile(np.mean(comp_c[idx], axis=1), [2.5, 97.5])
            mcn = paired_mcnemar_and_ci(prop_v, comp_v, rng, n_boot=n_boot)
            out.append(
                {
                    "regime": reg,
                    "comparator": comp,
                    "n_waves": len(wids),
                    "prop_cost_mean": float(np.mean(prop_c)),
                    "prop_cost_sd": float(np.std(prop_c, ddof=1)),
                    "prop_cost_ci_lo": float(b_prop_c[0]),
                    "prop_cost_ci_hi": float(b_prop_c[1]),
                    "comp_cost_mean": float(np.mean(comp_c)),
                    "comp_cost_sd": float(np.std(comp_c, ddof=1)),
                    "comp_cost_ci_lo": float(b_comp_c[0]),
                    "comp_cost_ci_hi": float(b_comp_c[1]),
                    "cost_diff_mean": float(np.mean(diff_c)),
                    "cost_diff_ci_lo": float(ci_lo),
                    "cost_diff_ci_hi": float(ci_hi),
                    "prop_viol_rate": mcn["rate_proposed"],
                    "comp_viol_rate": mcn["rate_comp"],
                    "viol_diff": mcn["diff"],
                    "viol_diff_ci_lo": mcn["diff_ci_lo"],
                    "viol_diff_ci_hi": mcn["diff_ci_hi"],
                    "n01_prop_safe_comp_viol": int(mcn["n01_prop_safe_comp_viol"]),
                    "n10_prop_viol_comp_safe": int(mcn["n10_prop_viol_comp_safe"]),
                    "mcnemar_p": mcn["mcnemar_p"],
                }
            )
    return out


# --- Mechanistic SEIHR Simulation for Controlled Ablation ---

def step_seihr(state: np.ndarray, beta: float, u: float, dt: float = 1.0) -> np.ndarray:
    S, E, I, H, R = state
    n_steps = int(round(1.0 / dt))
    for _ in range(n_steps):
        inf = beta * (1.0 - u) * S * I
        dS = -inf
        dE = inf - SIGMA * E
        dI = SIGMA * E - GAMMA * I
        dH = P_HOSP * GAMMA * I - ETA * H
        dR = (1.0 - P_HOSP) * GAMMA * I + ETA * H
        S = max(0.0, S + dt * dS)
        E = max(0.0, E + dt * dE)
        I = max(0.0, I + dt * dI)
        H = max(0.0, H + dt * dH)
        R = max(0.0, R + dt * dR)
    return np.array([S, E, I, H, R], dtype=float)


def simulate_wave(rng: np.random.Generator, regime: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate days 0..t_d+T under no control before t_d, returning (states, beta_true, y_obs)."""
    total_days = T_DECISION + HORIZON
    S0 = float(rng.uniform(0.88, 0.96))
    I0 = float(rng.uniform(3.2e-5, 1.35e-4))
    E0 = 1.2 * I0
    H0 = float(rng.uniform(4.0e-6, 1.8e-5))
    R0 = max(0.0, 1.0 - S0 - E0 - I0 - H0)
    x = np.array([S0, E0, I0, H0, R0], dtype=float)

    base_r0 = float(rng.uniform(1.50, 2.08))
    beta_base = base_r0 * GAMMA
    beta_true = np.zeros(total_days, dtype=float)
    rho_true = np.full(total_days, 0.35, dtype=float)

    jump_day = int(rng.integers(T_DECISION - 4, T_DECISION + 6))
    jump_mult = float(rng.uniform(1.35, 1.75))
    drop_mult = float(rng.uniform(0.35, 0.55))

    for t in range(total_days):
        wave_mod = 1.0 + 0.08 * np.sin(2.0 * np.pi * t / 18.0 + float(rng.uniform(-0.2, 0.2)))
        b = beta_base * wave_mod * float(np.exp(rng.normal(0.0, 0.03)))
        if regime in ("beta_jump", "combined") and t >= jump_day:
            b *= jump_mult
        if regime in ("reporting_drop", "combined") and t >= T_DECISION - 7:
            rho_true[t] = 0.35 * drop_mult
        beta_true[t] = b

    states = np.zeros((total_days + 1, 5), dtype=float)
    states[0] = x
    y_obs = np.zeros(total_days, dtype=float)
    for t in range(total_days):
        states[t + 1] = step_seihr(states[t], beta_true[t], u=0.0, dt=1.0)
        mean_inc = max(1e-9, rho_true[t] * SIGMA * states[t, 1])
        y_obs[t] = float(max(1e-9, mean_inc * np.exp(rng.normal(0.0, 0.08))))
    return states, beta_true, y_obs


def estimate_beta_and_state(y_obs_pre: np.ndarray, S_est_scale: float = 0.92) -> Tuple[float, np.ndarray, float]:
    """Causal pre-decision beta_hat and state_hat + shift score."""
    # Smooth incidence over last 5 days vs preceding 5 days
    recent = float(np.mean(y_obs_pre[-4:]))
    prev = float(np.mean(y_obs_pre[-9:-4]))
    early = float(np.mean(y_obs_pre[:10]))
    ratio = max(0.35, min(2.8, recent / max(1e-8, prev)))
    r_est = 1.0 + np.log(ratio) / (5.0 * GAMMA)
    beta_hat = max(0.18, min(0.80, (r_est * GAMMA) / S_est_scale))

    # Reconstruct pre-t_d state using nominal rho=0.35
    rho_nom = 0.35
    E_hat = recent / (rho_nom * SIGMA)
    I_hat = E_hat * (SIGMA / GAMMA)
    H_hat = P_HOSP * I_hat * (GAMMA / ETA) * 0.72
    cum_inf = float(np.sum(y_obs_pre) / rho_nom)
    S_hat = max(0.35, min(0.96, 0.92 - cum_inf))
    R_hat = max(0.0, 1.0 - S_hat - E_hat - I_hat - H_hat)
    x_hat = np.array([S_hat, E_hat, I_hat, H_hat, R_hat], dtype=float)

    # Shift score from drop vs early + innovation volatility
    diffs = np.diff(np.log(np.maximum(1e-8, y_obs_pre)))
    vol = float(np.std(diffs[-7:])) / max(1e-4, float(np.std(diffs[:12])))
    drop_z = abs(np.log(max(1e-8, np.mean(y_obs_pre[-5:]))) - np.log(max(1e-8, early))) / 0.35
    shift_score = 0.65 * drop_z + 0.35 * max(0.0, vol - 1.0) * 2.0
    return float(beta_hat), x_hat, float(shift_score)


def upper_envelope_peak(
    x_hat: np.ndarray,
    beta_upper: float,
    u: float,
    m_x: float,
) -> float:
    """Upper-envelope SEIHR peak under x <= m_x * x_hat (S_upper bounded in [0,1])."""
    S0, E0, I0, H0, R0 = x_hat
    x_up = np.array([min(1.0, m_x * S0), m_x * E0, m_x * I0, m_x * H0, R0], dtype=float)
    peak_h = float(x_up[3])
    curr = x_up.copy()
    for _ in range(HORIZON):
        S, E, I, H, R = curr
        # Exact upper bound holds S fixed at upper S or updates monotonically
        inf = beta_upper * (1.0 - u) * S * I
        dE = inf - SIGMA * E
        dI = SIGMA * E - GAMMA * I
        dH = P_HOSP * GAMMA * I - ETA * H
        curr = np.array([S, max(0.0, E + dE), max(0.0, I + dI), max(0.0, H + dH), R], dtype=float)
        peak_h = max(peak_h, float(curr[3]))
    return peak_h


def point_peak(x_hat: np.ndarray, beta_hat: float, u: float) -> float:
    curr = x_hat.copy()
    peak_h = float(curr[3])
    for _ in range(HORIZON):
        curr = step_seihr(curr, beta_hat, u, dt=1.0)
        peak_h = max(peak_h, float(curr[3]))
    return peak_h


def true_peak(x_true_td: np.ndarray, beta_fut: np.ndarray, u: float, dt: float = 1.0) -> float:
    curr = x_true_td.copy()
    peak_h = float(curr[3])
    for k in range(HORIZON):
        if dt >= 1.0:
            curr = step_seihr(curr, float(beta_fut[k]), u, dt=1.0)
            peak_h = max(peak_h, float(curr[3]))
        else:
            n_sub = int(round(1.0 / dt))
            for _ in range(n_sub):
                S, E, I, H, R = curr
                inf = float(beta_fut[k]) * (1.0 - u) * S * I
                curr = np.array([
                    max(0.0, S + dt * (-inf)),
                    max(0.0, E + dt * (inf - SIGMA * E)),
                    max(0.0, I + dt * (SIGMA * E - GAMMA * I)),
                    max(0.0, H + dt * (P_HOSP * GAMMA * I - ETA * H)),
                    max(0.0, R + dt * ((1.0 - P_HOSP) * GAMMA * I + ETA * H)),
                ], dtype=float)
                peak_h = max(peak_h, float(curr[3]))
    return peak_h


def run_ablation_suite() -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    rng = np.random.default_rng(20261209)

    # 1. Calibrate quantile q on 40 nominal calibration waves
    ratios = []
    shift_scores_cal = []
    for _ in range(40):
        states, beta_true, y_obs = simulate_wave(rng, "nominal")
        beta_hat, _, sh = estimate_beta_and_state(y_obs[:T_DECISION])
        beta_fut_max = float(np.max(beta_true[T_DECISION:]))
        ratios.append(beta_fut_max / beta_hat)
        shift_scores_cal.append(sh)

    q_cal = float(np.quantile(ratios, 0.925))
    shift_thresh = float(np.quantile(shift_scores_cal, 0.85))

    # 2. Generate 120 test waves (30 per regime)
    regimes = ["nominal", "beta_jump", "reporting_drop", "combined"]
    by_reg_wave: Dict[str, Dict[str, Dict[str, float]]] = {r: {} for r in regimes}
    variants = [
        ("full_set_aware_mx125", True, True, 1.25),
        ("envelope_only_mx125", True, False, 1.25),
        ("fallback_only_point", False, True, 1.00),
        ("point_control", False, False, 1.00),
        ("full_set_aware_mx100", True, True, 1.00),
        ("full_set_aware_mx150", True, True, 1.50),
    ]

    records: List[Dict[str, object]] = []
    subdaily_checks: List[Dict[str, float]] = []

    for reg in regimes:
        for w_idx in range(30):
            states, beta_true, y_obs = simulate_wave(rng, reg)
            x_true_td = states[T_DECISION]
            beta_fut = beta_true[T_DECISION:]
            beta_hat, x_hat, sh_score = estimate_beta_and_state(y_obs[:T_DECISION])
            sh_det = sh_score > shift_thresh

            for v_name, use_env, use_fb, m_x in variants:
                if use_fb and sh_det:
                    u_sel = float(U_GRID[-1])
                else:
                    u_sel = float(U_GRID[-1])
                    for u in U_GRID:
                        if use_env:
                            p_h = upper_envelope_peak(x_hat, q_cal * beta_hat, float(u), m_x)
                        else:
                            p_h = point_peak(x_hat, beta_hat, float(u))
                        if p_h <= H_MAX:
                            u_sel = float(u)
                            break

                peak_dt1 = true_peak(x_true_td, beta_fut, u_sel, dt=1.0)
                peak_dt01 = true_peak(x_true_td, beta_fut, u_sel, dt=0.1)
                viol_dt1 = int(peak_dt1 > H_MAX)
                viol_dt01 = int(peak_dt01 > H_MAX)
                records.append(
                    {
                        "regime": reg,
                        "wave": w_idx,
                        "variant": v_name,
                        "u": u_sel,
                        "cost": HORIZON * u_sel,
                        "peak_dt1": peak_dt1,
                        "peak_dt01": peak_dt01,
                        "viol_dt1": viol_dt1,
                        "viol_dt01": viol_dt01,
                    }
                )
                if v_name == "full_set_aware_mx125":
                    subdaily_checks.append(
                        {
                            "peak_dt1": peak_dt1,
                            "peak_dt01": peak_dt01,
                            "diff": peak_dt01 - peak_dt1,
                            "viol_dt1": float(viol_dt1),
                            "viol_dt01": float(viol_dt01),
                        }
                    )

    # Summarize per regime and overall across 120 waves
    summary_rows: List[Dict[str, object]] = []
    for v_name, _, _, _ in variants:
        v_recs = [r for r in records if r["variant"] == v_name]
        for reg in regimes + ["all_120"]:
            sub = v_recs if reg == "all_120" else [r for r in v_recs if r["regime"] == reg]
            n = len(sub)
            v1 = np.array([r["viol_dt1"] for r in sub], dtype=float)
            v01 = np.array([r["viol_dt01"] for r in sub], dtype=float)
            c = np.array([r["cost"] for r in sub], dtype=float)
            summary_rows.append(
                {
                    "variant": v_name,
                    "regime": reg,
                    "n_waves": n,
                    "viol_dt1_count": int(np.sum(v1)),
                    "viol_dt1_rate": float(np.mean(v1)),
                    "viol_dt01_count": int(np.sum(v01)),
                    "viol_dt01_rate": float(np.mean(v01)),
                    "cost_mean": float(np.mean(c)),
                    "cost_sd": float(np.std(c, ddof=1)),
                }
            )

    subdaily_summary = {
        "n_waves": len(subdaily_checks),
        "mean_peak_dt1": float(np.mean([d["peak_dt1"] for d in subdaily_checks])),
        "mean_peak_dt01": float(np.mean([d["peak_dt01"] for d in subdaily_checks])),
        "max_abs_diff": float(np.max(np.abs([d["diff"] for d in subdaily_checks]))),
        "viol_dt1_count": int(sum(d["viol_dt1"] for d in subdaily_checks)),
        "viol_dt01_count": int(sum(d["viol_dt01"] for d in subdaily_checks)),
        "q_cal": q_cal,
        "shift_thresh": shift_thresh,
    }
    return summary_rows, subdaily_summary


def main() -> None:
    rng = np.random.default_rng(20261209)
    source_rows = load_source_rows()

    # 1. Overall & per-regime paired inferential audit on frozen 105 confirmatory waves
    paired_stats = paired_cost_stats(source_rows, rng)

    # Pooled across all 105 waves
    by_wave: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row in source_rows:
        by_wave.setdefault(row["wave_id"], {})[row["method"]] = {
            "viol": int(row["violation"]),
            "cost": float(row["intervention_cost"]),
        }
    all_wids = sorted(by_wave.keys())
    prop_v_all = np.array([by_wave[w]["proposed"]["viol"] for w in all_wids])
    prop_c_all = np.array([by_wave[w]["proposed"]["cost"] for w in all_wids])
    pooled_stats = []
    for comp in ["point_mpc", "epiestim_core", "oracle", "always_max"]:
        comp_v_all = np.array([by_wave[w][comp]["viol"] for w in all_wids])
        comp_c_all = np.array([by_wave[w][comp]["cost"] for w in all_wids])
        mcn = paired_mcnemar_and_ci(prop_v_all, comp_v_all, rng)
        diff_c = prop_c_all - comp_c_all
        idx = rng.integers(0, len(all_wids), size=(10000, len(all_wids)))
        ci_c = np.percentile(np.mean(diff_c[idx], axis=1), [2.5, 97.5])
        pooled_stats.append(
            {
                "comparator": comp,
                "n_waves": len(all_wids),
                "prop_viol": int(np.sum(prop_v_all)),
                "comp_viol": int(np.sum(comp_v_all)),
                "mcnemar_p": mcn["mcnemar_p"],
                "viol_diff": mcn["diff"],
                "viol_diff_ci_lo": mcn["diff_ci_lo"],
                "viol_diff_ci_hi": mcn["diff_ci_hi"],
                "n01": int(mcn["n01_prop_safe_comp_viol"]),
                "n10": int(mcn["n10_prop_viol_comp_safe"]),
                "prop_cost_mean": float(np.mean(prop_c_all)),
                "comp_cost_mean": float(np.mean(comp_c_all)),
                "cost_diff_mean": float(np.mean(diff_c)),
                "cost_diff_ci_lo": float(ci_c[0]),
                "cost_diff_ci_hi": float(ci_c[1]),
            }
        )

    # Save paired stats CSV
    with open(RESULTS_DIR / "confirmatory_paired_stats.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_stats[0].keys()))
        writer.writeheader()
        writer.writerows(paired_stats)

    # 2. Run controlled CPU SEIHR ablation (120 waves)
    ablation_rows, subdaily = run_ablation_suite()
    with open(RESULTS_DIR / "seihr_ablation_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    report = {
        "pooled_105_paired_stats": pooled_stats,
        "by_regime_paired_stats": paired_stats,
        "ablation_all_120": [r for r in ablation_rows if r["regime"] == "all_120"],
        "subdaily_check": subdaily,
    }
    with open(RESULTS_DIR / "seihr_ablation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("POOLED 105 PAIRED STATS:")
    for s in pooled_stats:
        print(s)
    print("\nABLATION ALL 120:")
    for r in report["ablation_all_120"]:
        print(r)
    print("\nSUBDAILY CHECK:", subdaily)


if __name__ == "__main__":
    main()
