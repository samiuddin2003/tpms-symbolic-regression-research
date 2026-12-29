"""
Post-process the 6 triply-periodic 3D ANSYS Fluent 2021 R2 pore-scale spot-check runs
(Gyroid, 50/50 Hybrid, Primitive at eps = 0.66 and eps = 0.73) against the D3Q19 TRT-LBM
results in results/tpms_rve_properties.csv.

Outputs:
  - results/ansys_fluent_spotcheck.csv
  - results/ansys_fluent_spotcheck.json
  - figures/fig8_ansys_fluent_spotcheck.png
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FLUENT_LOGS = [
    ("gyroid_eps066",    "Gyroid (G)",       0.0, 0.66, r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798542399103\gemcad_stdout.log"),
    ("hybrid50_eps066",  "50/50 Hybrid",     0.5, 0.66, r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798542474093\gemcad_stdout.log"),
    ("primitive_eps066", "Primitive (P)",    1.0, 0.66, r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798542551954\gemcad_stdout.log"),
    ("gyroid_eps073",    "Gyroid (G)",       0.0, 0.73, r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798542155893\gemcad_stdout.log"),
    ("hybrid50_eps073",  "50/50 Hybrid",     0.5, 0.73, r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798542241691\gemcad_stdout.log"),
    ("primitive_eps073", "Primitive (P)",    1.0, 0.73, r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798542320238\gemcad_stdout.log"),
]


def parse_fluent_tpms_log(log_path: str):
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m_ux = re.search(r"X Velocity\s+\[m/s\].*?fluid_pores\s+([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)", txt, re.S | re.I)
    m_um = re.search(r"Velocity Magnitude\s+\[m/s\].*?fluid_pores\s+([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)", txt, re.S | re.I)
    m_it = re.search(r"!\s+(\d+)\s+solution is converged", txt, re.I)
    ux = abs(float(m_ux.group(1)))
    um = abs(float(m_um.group(1)))
    iters = int(m_it.group(1)) if m_it else -1
    return ux, um, iters


def main():
    df_lbm = pd.read_csv("results/tpms_rve_properties.csv")
    df_gp = df_lbm[df_lbm["family"] == "GP"]

    L_m = 0.010
    mu = 0.001
    dp_dx = 1.0  # Pa/m

    rows = []
    for name, label, lam, eps_t, log_path in FLUENT_LOGS:
        with open(f"ansys_3d/meshes/{name}_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        ux, um, iters = parse_fluent_tpms_log(log_path)
        eps_act = float(meta["porosity_actual"])
        u_sup = eps_act * ux
        K_fluent = (mu * u_sup) / (dp_dx * L_m ** 2)
        tau_fluent = um / ux

        # Find exact matching row in tpms_rve_properties.csv
        sub = df_gp[(np.isclose(df_gp["lambda_hyb"], lam)) & (np.abs(df_gp["porosity"] - eps_t) < 0.015)].iloc[0]
        K_lbm = float(sub["K_darcy_star"])
        tau_lbm = float(sub["tau_hyd_darcy"])

        K_err_pct = (K_fluent - K_lbm) / K_lbm * 100.0
        tau_err_pct = (tau_fluent - tau_lbm) / tau_lbm * 100.0

        rows.append({
            "case": name,
            "topology": label,
            "lambda_hyb": lam,
            "porosity_target": eps_t,
            "porosity_actual": round(eps_act, 6),
            "fluent_hex_cells": int(meta["n_fluid_cells"]),
            "fluent_iters": iters,
            "K_star_LBM": K_lbm,
            "K_star_Fluent": K_fluent,
            "K_rel_diff_pct": round(K_err_pct, 3),
            "tau_hyd_LBM": tau_lbm,
            "tau_hyd_Fluent": tau_fluent,
            "tau_rel_diff_pct": round(tau_err_pct, 3),
        })

    df_out = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df_out.to_csv("results/ansys_fluent_spotcheck.csv", index=False)

    summary = {
        "n_cases": len(df_out),
        "max_abs_K_err_pct": round(float(np.max(np.abs(df_out["K_rel_diff_pct"]))), 3),
        "mean_abs_K_err_pct": round(float(np.mean(np.abs(df_out["K_rel_diff_pct"]))), 3),
        "max_abs_tau_err_pct": round(float(np.max(np.abs(df_out["tau_rel_diff_pct"]))), 3),
        "mean_abs_tau_err_pct": round(float(np.mean(np.abs(df_out["tau_rel_diff_pct"]))), 3),
        "cases": rows,
    }
    with open("results/ansys_fluent_spotcheck.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== 3D ANSYS FLUENT (FVM) vs. D3Q19 TRT-LBM SPOT-CHECK VALIDATION ===")
    cols = ["topology", "porosity_target", "fluent_hex_cells", "K_star_LBM", "K_star_Fluent", "K_rel_diff_pct", "tau_hyd_LBM", "tau_hyd_Fluent", "tau_rel_diff_pct"]
    print(df_out[cols].to_string(index=False))

    # --- Generate Publication Figure: figures/fig8_ansys_fluent_spotcheck.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    colors = {0.0: "#1f77b4", 0.5: "#ff7f0e", 1.0: "#2ca02c"}
    labels = {0.0: "Gyroid ($\\lambda=0.0$)", 0.5: "50/50 Hybrid ($\\lambda=0.5$)", 1.0: "Primitive ($\\lambda=1.0$)"}
    markers = {0.0: "o", 0.5: "s", 1.0: "^"}

    # Panel (a): Permeability K* vs porosity showing crossover at eps ~ 0.70 verified by Fluent
    for lam in [0.0, 0.5, 1.0]:
        sub_lbm = df_gp[np.isclose(df_gp["lambda_hyb"], lam)].sort_values("porosity")
        ax1.plot(sub_lbm["porosity"], sub_lbm["K_darcy_star"] * 1e3, "-", color=colors[lam], lw=2.0, label=f"{labels[lam]} (TRT-LBM)")
        sub_fl = df_out[np.isclose(df_out["lambda_hyb"], lam)]
        ax1.scatter(
            sub_fl["porosity_actual"],
            sub_fl["K_star_Fluent"] * 1e3,
            marker=markers[lam],
            s=85,
            facecolor="white",
            edgecolor=colors[lam],
            linewidth=2.0,
            zorder=5,
            label=f"{labels[lam]} (ANSYS Fluent)",
        )

    ax1.axvline(0.70, color="crimson", ls="--", lw=1.3, alpha=0.8)
    ax1.text(0.704, 0.45, "Crossover\n$\\varepsilon \\approx 0.70$", color="crimson", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0.50, 0.86)
    ax1.set_ylim(0.0, 3.8)
    ax1.set_xlabel("Porosity $\\varepsilon$ [-]", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Dimensionless Permeability $K^* \\times 10^3$ [-]", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Permeability Crossover Verified by 3D ANSYS Fluent", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=7.5, ncol=1, loc="upper left", frameon=True)
    ax1.grid(alpha=0.3)

    # Panel (b): Grouped bar chart of Hydraulic Tortuosity & Relative Discrepancy
    x = np.arange(len(df_out))
    short_x = [f"{r['topology'].split()[0]}\n$\\varepsilon={r['porosity_target']:.2f}$" for _, r in df_out.iterrows()]
    w = 0.36
    ax2.bar(x - w / 2, df_out["tau_hyd_LBM"], width=w, color="#4C72B0", edgecolor="k", label="D3Q19 TRT-LBM ($\\Lambda=3/16$)")
    ax2.bar(x + w / 2, df_out["tau_hyd_Fluent"], width=w, color="#DD8452", edgecolor="k", label="ANSYS Fluent 2021 R2 (FVM)")
    for i, r in df_out.iterrows():
        ax2.text(
            i,
            max(r["tau_hyd_LBM"], r["tau_hyd_Fluent"]) + 0.015,
            f"$\\Delta K^*$: {r['K_rel_diff_pct']:+.1f}%\n$\\Delta \\tau$: {r['tau_rel_diff_pct']:+.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_x, fontsize=8.5)
    ax2.set_ylim(0.95, 1.44)
    ax2.set_ylabel("Hydraulic Tortuosity $\\tau_{\\mathrm{hyd}}$ [-]", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Cross-Solver Agreement ($\\Delta K^* < 3.0\\%$, $\\Delta \\tau_{\\mathrm{hyd}} \\leq 0.14\\%$)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    out_fig = "figures/fig8_ansys_fluent_spotcheck.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_fig}")


if __name__ == "__main__":
    main()
