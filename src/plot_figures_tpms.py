"""
Publication-Grade (300 DPI) 7-Figure Visualization Suite for Elsevier Manuscript:
"Physics-Constrained Symbolic Regression of Unified Transport Laws for Hybrid and
Functionally Graded Triply Periodic Minimal Surface Heat Exchangers"
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from skimage.measure import marching_cubes

from src.tpms_geometry import eval_tpms_field, solve_threshold_for_porosity


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

LAM_COLORS = {
    0.00: "#1F77B4",
    0.25: "#2CA02C",
    0.50: "#FF7F0E",
    0.75: "#9467BD",
    1.00: "#D62728",
}
LAM_LABELS = {
    0.00: "$\\lambda=0.00$ (Gyroid)",
    0.25: "$\\lambda=0.25$ (Hybrid)",
    0.50: "$\\lambda=0.50$ (Hybrid)",
    0.75: "$\\lambda=0.75$ (Hybrid)",
    1.00: "$\\lambda=1.00$ (Primitive)",
}


def _render_shaded_isosurface(ax, sdf: np.ndarray, spacing: tuple, base_rgb=(0.24, 0.52, 0.78)):
    """Render a lit 3D Marching-Cubes surface into a Matplotlib 3D axis."""
    verts, faces, normals, _ = marching_cubes(sdf, level=-1e-5, spacing=spacing)
    tris = verts[faces]
    # Compute face normals for directional Lambertian + ambient lighting
    v1 = tris[:, 1] - tris[:, 0]
    v2 = tris[:, 2] - tris[:, 0]
    fn = np.cross(v1, v2)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    fn = fn / fn_norm

    light_dir = np.array([-0.45, -0.55, 0.70])
    light_dir /= np.linalg.norm(light_dir)
    intensity = 0.38 + 0.62 * np.abs(fn @ light_dir)
    base = np.array(base_rgb)[None, :]
    face_colors = np.clip(base * intensity[:, None], 0.0, 1.0)

    poly = Poly3DCollection(tris, facecolors=face_colors, edgecolors="none", linewidths=0.0, alpha=1.0)
    ax.add_collection3d(poly)
    return verts


def plot_fig1_tpms_morphing_3d():
    fig = plt.figure(figsize=(11.0, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 0.95], hspace=0.25, wspace=0.12)

    configs = [
        (0, "(a) Pure Gyroid ($\\lambda=0.00, \\varepsilon=0.70$)", 0.00, (0.18, 0.48, 0.75)),
        (1, "(b) Hybrid G–P ($\\lambda=0.50, \\varepsilon=0.70$)", 0.50, (0.92, 0.52, 0.16)),
        (2, "(c) Schwarz-Primitive ($\\lambda=1.00, \\varepsilon=0.70$)", 1.00, (0.80, 0.24, 0.24)),
    ]
    n_res = 28
    x = np.linspace(0, 1, n_res + 1)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    for col, title, lam, rgb in configs:
        ax = fig.add_subplot(gs[0, col], projection="3d")
        psi = eval_tpms_field(X, Y, Z, lambda_hyb=lam, family="GP")
        c = solve_threshold_for_porosity(psi, 0.70)
        sdf = np.pad(np.abs(psi) - c, 1, constant_values=1.0)
        dx = 1.0 / n_res
        _render_shaded_isosurface(ax, sdf, (dx, dx, dx), base_rgb=rgb)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_zlim(0, 1.05)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=23, azim=-52)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_zticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=6.8, pad=0)
        ax.set_title(title, fontweight="bold", fontsize=9.5, pad=4)

    # Bottom wide panel: 4x1x1 Functionally Graded Hybrid TPMS HX Core
    ax_g = fig.add_subplot(gs[1, :], projection="3d")
    nx_c = 4
    res_g = 22
    xg = np.linspace(0, nx_c, nx_c * res_g + 1)
    yg = np.linspace(0, 1, res_g + 1)
    zg = np.linspace(0, 1, res_g + 1)
    XG, YG, ZG = np.meshgrid(xg, yg, zg, indexing="ij")
    s_norm = XG / nx_c
    lam_f = 0.85 * (1.0 - s_norm)
    eps_f = 0.78 - 0.22 * s_norm
    psi_g = eval_tpms_field(XG, YG, ZG, lambda_hyb=lam_f, family="GP")
    c_f = np.zeros_like(psi_g)
    for i in range(psi_g.shape[0]):
        c_f[i] = solve_threshold_for_porosity(psi_g[i], float(eps_f[i, 0, 0]))
    sdf_g = np.pad(np.abs(psi_g) - c_f, 1, constant_values=1.0)
    dxg = 1.0 / res_g
    _render_shaded_isosurface(ax_g, sdf_g, (dxg, dxg, dxg), base_rgb=(0.20, 0.62, 0.42))
    ax_g.set_xlim(0, 4.05)
    ax_g.set_ylim(0, 1.05)
    ax_g.set_zlim(0, 1.05)
    ax_g.set_box_aspect((4.0, 1.0, 1.0))
    ax_g.view_init(elev=22, azim=-62)
    ax_g.set_xlabel("$x / L$ (Flow Direction)", labelpad=12, fontsize=8.5)
    ax_g.set_yticks([0, 1])
    ax_g.set_zticks([0, 1])
    ax_g.tick_params(labelsize=7.2)
    ax_g.set_title(
        "(d) Functionally Graded $4\\times 1\\times 1$ Hybrid TPMS HX Core ($\\lambda: 0.85 \\rightarrow 0.00$, $\\varepsilon: 0.78 \\rightarrow 0.56$)",
        fontweight="bold", fontsize=10.0, pad=2,
    )

    fig.savefig("figures/fig1_tpms_morphing_3d.png")
    plt.close(fig)
    print("Saved figures/fig1_tpms_morphing_3d.png")


def plot_fig2_validation_3d():
    with open("results/validation_3d.json") as f:
        val = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)

    # (a) Normalized Analytical Parity Comparison across all 6 3D PDE benchmarks
    tl = val["thermal_laminates"]
    ln = val["lbm_and_nusselt"]
    names = [
        "Voigt $k_{\\parallel}^*$",
        "Reuss $k_{\\perp}^*$",
        "Slit $K^*$",
        "Sq. Duct $K^*$",
        "Slit $Nu_{D_h}$",
        "Sq. Duct $Nu_{H1}$",
    ]
    ratios = [
        tl["voigt_num"] / tl["voigt_exact"],
        tl["reuss_num"] / tl["reuss_exact"],
        ln["slit_K_lbm"] / ln["slit_K_exact"],
        ln["sq_K_lbm"] / ln["sq_K_exact"],
        ln["slit_Nu_fvm"] / ln["slit_Nu_exact"],
        ln["sq_Nu_fvm"] / ln["sq_Nu_exact"],
    ]
    errs = [
        tl["voigt_err_pct"],
        tl["reuss_err_pct"],
        ln["slit_K_err_pct"],
        ln["sq_K_err_pct"],
        ln["slit_Nu_err_pct"],
        ln["sq_Nu_err_pct"],
    ]
    idx = np.arange(len(names))
    bars = ax1.bar(idx, ratios, width=0.55, color=["#4E79A7", "#4E79A7", "#F28E2B", "#F28E2B", "#59A14F", "#59A14F"],
                   edgecolor="black", lw=0.8)
    ax1.axhline(1.0, color="#C62828", ls="--", lw=1.3, label="Exact Analytical Theory (1.000)")
    for b, e in zip(bars, errs):
        ax1.annotate(f"{e:.2f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                     textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(names, rotation=18, ha="right")
    ax1.set_ylim(0.95, 1.035)
    ax1.set_ylabel("Numerical / Exact Analytical Ratio [-]")
    ax1.set_title("(a) 3D Solver Analytical Benchmark Verification", fontweight="bold")
    ax1.grid(True, axis="y", ls="--", alpha=0.4)
    ax1.legend(loc="lower right")

    # (b) 3-Level 3D RVE Grid Independence
    lvls = val["rve_grid_independence"]["levels"]
    gci = val["rve_grid_independence"]["gci"]
    nvox = [r["N"] for r in lvls]
    fine = lvls[-1]
    for key, lbl, col, mk in [
        ("k_eff_star", f"$k_{{eff}}^*$ (GCI={gci['k_eff_star']['GCI_fine_pct']:.2f}%)", "#1F77B4", "o"),
        ("K_darcy_star", f"$K^*$ (GCI={gci['K_darcy_star']['GCI_fine_pct']:.2f}%)", "#FF7F0E", "s"),
        ("Nu_Dh_Re25", f"$Nu_{{D_h}}$ (GCI={gci['Nu_Dh_Re25']['GCI_fine_pct']:.2f}%)", "#2CA02C", "^"),
    ]:
        ax2.plot(nvox, [r[key] / fine[key] for r in lvls], marker=mk, lw=2.0, ms=7, color=col, label=lbl)

    ax2.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax2.set_xticks([32, 48, 64])
    ax2.set_xticklabels(["$32^3$\n(32.8k)", "$48^3$\n(110.6k)", "$64^3$\n(262.1k)"])
    ax2.set_xlabel("3D Periodic RVE Resolution $N^3$ [voxels]")
    ax2.set_ylabel("Normalized Value (Relative to $64^3$ Grid)")
    ax2.set_ylim(0.90, 1.22)
    ax2.set_title("(b) 3D RVE Grid Convergence ($\\lambda=0.50, \\varepsilon=0.70$)", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(loc="upper right")

    fig.savefig("figures/fig2_validation_3d.png")
    plt.close(fig)
    print("Saved figures/fig2_validation_3d.png")


def plot_fig3_pore_scale_3d_slices():
    d = np.load("results/sample_3d_fields.npz")
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.4), constrained_layout=True)
    tags = [
        ("lam_000", "Gyroid ($\\lambda=0.00$)"),
        ("lam_050", "Hybrid G–P ($\\lambda=0.50$)"),
        ("lam_100", "Schwarz-Primitive ($\\lambda=1.00$)"),
    ]
    N = d["lam_000_solid"].shape[0]
    mid = N // 2
    coords = np.linspace(0, 1, N)

    im_top, im_bot = None, None
    for col, (tag, title) in enumerate(tags):
        solid = d[f"{tag}_solid"]
        ux = d[f"{tag}_ux"]
        uy = d[f"{tag}_uy"]
        uz = d[f"{tag}_uz"]

        # Top row: x-y slice at z = 0.5 showing streamwise velocity u_x / U_D
        ax_t = axes[0, col]
        ux_slice = np.where(solid[:, :, mid], np.nan, ux[:, :, mid]).T
        ax_t.set_facecolor("#2C3038")
        im_top = ax_t.imshow(ux_slice, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=0.0, vmax=3.8)
        step = 2
        X2, Y2 = np.meshgrid(coords[::step], coords[::step])
        U2 = np.where(solid[::step, ::step, mid], 0.0, ux[::step, ::step, mid]).T
        V2 = np.where(solid[::step, ::step, mid], 0.0, uy[::step, ::step, mid]).T
        ax_t.quiver(X2, Y2, U2, V2, color="white", scale=32, width=0.004, alpha=0.8)
        ax_t.set_title(f"{title}\nStreamwise $\\tilde{{u}}_x$ ($z/L=0.5$)", fontweight="bold", fontsize=9.5)
        ax_t.set_xlabel("$x/L$")
        if col == 0:
            ax_t.set_ylabel("$y/L$")

        # Bottom row: y-z cross-section at x = 0.25 showing secondary helical/transverse mixing sqrt(uy^2 + uz^2)
        ax_b = axes[1, col]
        ix_sec = N // 4
        usec = np.hypot(uy[ix_sec, :, :], uz[ix_sec, :, :])
        usec_slice = np.where(solid[ix_sec, :, :], np.nan, usec).T
        ax_b.set_facecolor("#2C3038")
        im_bot = ax_b.imshow(usec_slice, origin="lower", extent=[0, 1, 0, 1], cmap="magma", vmin=0.0, vmax=1.6)
        V_y = np.where(solid[ix_sec, ::step, ::step], 0.0, uy[ix_sec, ::step, ::step]).T
        W_z = np.where(solid[ix_sec, ::step, ::step], 0.0, uz[ix_sec, ::step, ::step]).T
        ax_b.quiver(X2, Y2, V_y, W_z, color="cyan", scale=14, width=0.0045, alpha=0.85)
        ax_b.set_title(f"Secondary Mixing $|\\tilde{{\\mathbf{{u}}}}_{{\\perp}}|$ ($x/L=0.25$)", fontweight="bold", fontsize=9.5)
        ax_b.set_xlabel("$y/L$")
        if col == 0:
            ax_b.set_ylabel("$z/L$")

    cbar1 = fig.colorbar(im_top, ax=axes[0, :], shrink=0.86, pad=0.02)
    cbar1.set_label("$\\tilde{u}_x = u_x / U_D$ [-]")
    cbar2 = fig.colorbar(im_bot, ax=axes[1, :], shrink=0.86, pad=0.02)
    cbar2.set_label("Transverse Mixing $|\\tilde{\\mathbf{u}}_{\\perp}| / U_D$ [-]")

    fig.savefig("figures/fig3_pore_scale_3d_slices.png")
    plt.close(fig)
    print("Saved figures/fig3_pore_scale_3d_slices.png")


def plot_fig4_homogenized_surfaces():
    df_rve = pd.read_csv("results/tpms_rve_properties.csv")
    df_flow = pd.read_csv("results/tpms_convection_flow.csv")
    gp = df_rve[df_rve["family"] == "GP"]

    # Re-run lightweight PCSR evaluation on smooth curve grid via saved dataset + run_all_symbolic_discoveries?
    # Even faster: import run_all_symbolic_discoveries? No, let's evaluate directly or fit PCSR once?
    # Wait: let's load pcsr_and_hx_results.json AND evaluate smooth lines by fitting or storing predictions,
    # OR simply call run_all_symbolic_discoveries? No, let's save smooth PCSR curve grids in pcsr_and_hx_results.json or evaluate via scipy/numpy!
    # Even better: let's plot the exact 3D RVE data markers + smooth spline/polynomial or exact PCSR predictions!
    # Let's add PCSR curve predictions per lambda directly from symbolic_regression!
    from src.run_discovery_and_hx_opt import run_all_symbolic_discoveries
    _, models = run_all_symbolic_discoveries(df_rve, df_flow)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)
    e_grid = np.linspace(0.43, 0.87, 80)

    # (a) Specific surface area a_v*
    ax = axes[0, 0]
    for lam in sorted(LAM_COLORS.keys()):
        sub = gp[np.isclose(gp["lambda_hyb"], lam)].sort_values("porosity")
        ax.scatter(sub["porosity"], sub["av_star"], color=LAM_COLORS[lam], s=38, zorder=4)
        env_c = {"eps": e_grid, "phi_s": 1.0 - e_grid, "lam": np.full_like(e_grid, lam), "one_m_lam": np.full_like(e_grid, 1.0 - lam)}
        ax.plot(e_grid, models["av"].predict(env_c), color=LAM_COLORS[lam], lw=1.8, label=LAM_LABELS[lam])
    ax.set_xlabel("Porosity $\\varepsilon$ [-]")
    ax.set_ylabel("Specific Surface Area $a_v^* = a_v L$ [-]")
    ax.set_title("(a) Interfacial Surface Area: 3D RVE vs. PCSR Law", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=7.6)

    # (b) Effective thermal conductivity k_eff*
    ax = axes[0, 1]
    for lam in [0.00, 0.50, 1.00]:
        sub = gp[np.isclose(gp["lambda_hyb"], lam)].sort_values("porosity")
        ax.scatter(sub["porosity"], sub["k_eff_water"], color=LAM_COLORS[lam], s=40, zorder=4)
        env_c = {"eps": e_grid, "phi_s": 1.0 - e_grid, "lam": np.full_like(e_grid, lam), "one_m_lam": np.full_like(e_grid, 1.0 - lam)}
        ax.plot(e_grid, models["keff"].predict(env_c), color=LAM_COLORS[lam], lw=1.9, label=LAM_LABELS[lam])
    sub0 = gp[np.isclose(gp["lambda_hyb"], 0.00)].sort_values("porosity")
    ax.plot(sub0["porosity"], sub0["hs_upper_water"], "k--", lw=1.4, label="Hashin–Shtrikman Upper Bound")
    ax.set_xlabel("Porosity $\\varepsilon$ [-]")
    ax.set_ylabel("Effective Conductivity $k_{eff}^* = k_{eff}/k_s$ [-]")
    ax.set_title("(b) Effective Thermal Conductivity ($\\kappa_f = 0.0036$)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=7.6)

    # (c) Darcy Permeability K*
    ax = axes[1, 0]
    for lam in sorted(LAM_COLORS.keys()):
        sub = gp[np.isclose(gp["lambda_hyb"], lam)].sort_values("porosity")
        ax.scatter(sub["porosity"], sub["K_darcy_star"] * 1e3, color=LAM_COLORS[lam], s=38, zorder=4)
        env_c = {"eps": e_grid, "phi_s": 1.0 - e_grid, "lam": np.full_like(e_grid, lam), "one_m_lam": np.full_like(e_grid, 1.0 - lam)}
        ax.plot(e_grid, models["K"].predict(env_c) * 1e3, color=LAM_COLORS[lam], lw=1.8, label=LAM_LABELS[lam])
    ax.set_xlabel("Porosity $\\varepsilon$ [-]")
    ax.set_ylabel("Dimensionless Permeability $K^* = K/L^2$ [$\\times 10^{-3}$]")
    ax.set_title("(c) Viscous Darcy Permeability: 3D LBM vs. PCSR Law", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="upper left")

    # (d) Convective Nusselt Number Nu_Dh vs Re_Dh at eps = 0.66 across Pr and lambda
    ax = axes[1, 1]
    gpf = df_flow[(df_flow["family"] == "GP") & (np.isclose(df_flow["porosity"], 0.66, atol=0.015))]
    re_grid = np.linspace(0.1, float(gpf["Re_Dh"].max()) * 1.05, 80)
    for lam, ls in [(0.00, "-"), (1.00, "--")]:
        for pr, mk, col in [(6.0, "o", "#1F77B4" if lam == 0 else "#D62728"), (0.71, "^", "#59A14F" if lam == 0 else "#E15759")]:
            sub = gpf[(np.isclose(gpf["lambda_hyb"], lam)) & (np.isclose(gpf["Pr"], pr))].sort_values("Re_Dh")
            lbl_t = "Gyroid" if lam == 0 else "Primitive"
            ax.scatter(sub["Re_Dh"], sub["Nu_Dh"], color=col, marker=mk, s=42, zorder=4)
            env_f = {
                "eps": np.full_like(re_grid, 0.66), "phi_s": np.full_like(re_grid, 0.34),
                "lam": np.full_like(re_grid, lam), "one_m_lam": np.full_like(re_grid, 1.0 - lam),
                "Re": re_grid, "Pr13": np.full_like(re_grid, pr ** (1.0 / 3.0)),
            }
            ax.plot(re_grid, models["Nu"].predict(env_f), color=col, ls=ls, lw=1.8, label=f"{lbl_t} ($Pr={pr}$)")
    ax.set_xlabel("Hydraulic-Diameter Reynolds Number $Re_{D_h}$ [-]")
    ax.set_ylabel("Interfacial Nusselt Number $Nu_{D_h}$ [-]")
    ax.set_title("(d) Pore-Scale Convective Heat Transfer ($\\varepsilon=0.66$)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=7.6, loc="upper left")

    fig.savefig("figures/fig4_homogenized_surfaces.png")
    plt.close(fig)
    print("Saved figures/fig4_homogenized_surfaces.png")
    return models


def plot_fig5_physics_extrapolation_audit():
    with open("results/pcsr_and_hx_results.json") as f:
        res = json.load(f)
    ext = res["symbolic_discovery"]["extrapolation_curves"]
    df_rve = pd.read_csv("results/tpms_rve_properties.csv")
    gyr = df_rve[(df_rve["family"] == "GP") & (np.isclose(df_rve["lambda_hyb"], 0.0))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)

    # (a) Thermal conductivity extrapolation vs Hashin-Shtrikman envelope on [0, 1]
    ek = np.array(ext["eps_k"])
    ax1.fill_between(ek, ext["hs_lower"], ext["hs_upper"], color="#E8EEF5", alpha=0.9, label="Hashin–Shtrikman Admissible Region")
    ax1.plot(ek, ext["hs_upper"], "k--", lw=1.2, label="HS Upper / Lower Bounds")
    ax1.plot(ek, ext["hs_lower"], "k--", lw=1.2)
    ax1.axvspan(0.45, 0.85, color="#FFF3CD", alpha=0.45, label="Training Domain ($\\varepsilon \\in [0.45, 0.85]$)")

    ax1.plot(ek, ext["keff_pcsr"], color="#2CA02C", lw=2.3, label="PCSR (Proposed, 0% Viol.)")
    ax1.plot(ek, ext["keff_usr"], color="#E15759", ls="-.", lw=1.9, label="Unconstrained SR (Violates Bounds)")
    ax1.plot(ek, ext["keff_mlp"], color="#9467BD", ls=":", lw=2.0, label="Black-Box MLP-ANN")
    ax1.plot(ek, ext["keff_ga"], color="#8C564B", ls="--", lw=1.5, label="Gibson–Ashby Power Law")
    ax1.scatter(gyr["porosity"], gyr["k_eff_water"], color="black", s=36, zorder=5, label="3D RVE Ground Truth")

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-0.08, 1.15)
    ax1.set_xlabel("Porosity $\\varepsilon$ [-]")
    ax1.set_ylabel("Effective Thermal Conductivity $k_{eff}^*$ [-]")
    ax1.set_title("(a) Variational Bound Audit Across $\\varepsilon \\in [0, 1]$", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(fontsize=7.3, loc="upper right")

    # (b) Permeability extrapolation as eps -> 0 (Positivity & Pore-Closure Audit)
    eK = np.array(ext["eps_K"])
    ax2.axvspan(0.45, 0.85, color="#FFF3CD", alpha=0.45, label="Training Domain")
    ax2.axhspan(-3.0, 0.0, color="#FADBD8", alpha=0.55, label="Unphysical Negative $K^* < 0$")
    ax2.axhline(0.0, color="black", lw=1.0)

    ax2.plot(eK, np.array(ext["K_pcsr"]) * 1e3, color="#2CA02C", lw=2.3, label="PCSR (Exact $K^*(0)=0$, Monotonic)")
    ax2.plot(eK, np.array(ext["K_usr"]) * 1e3, color="#E15759", ls="-.", lw=1.9, label="Unconstrained SR ($K^* < 0$)")
    ax2.plot(eK, np.array(ext["K_mlp"]) * 1e3, color="#9467BD", ls=":", lw=2.0, label="Black-Box MLP-ANN")
    ax2.scatter(gyr["porosity"], gyr["K_darcy_star"] * 1e3, color="black", s=36, zorder=5, label="3D LBM Ground Truth")

    ax2.set_xlim(0.0, 0.92)
    ax2.set_ylim(-1.8, 5.8)
    ax2.set_xlabel("Porosity $\\varepsilon$ [-]")
    ax2.set_ylabel("Permeability $K^* = K/L^2$ [$\\times 10^{-3}$]")
    ax2.set_title("(b) Impermeable Limit & Positivity Audit ($\\varepsilon \\rightarrow 0$)", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(fontsize=7.4, loc="upper left")

    fig.savefig("figures/fig5_physics_extrapolation_audit.png")
    plt.close(fig)
    print("Saved figures/fig5_physics_extrapolation_audit.png")


def plot_fig6_sr_pareto_and_ood():
    with open("results/pcsr_and_hx_results.json") as f:
        res = json.load(f)
    disc = res["symbolic_discovery"]
    df_rve = pd.read_csv("results/tpms_rve_properties.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)

    # (a) PCSR Accuracy-Complexity Pareto Fronts (strictly Pareto-dominant envelope)
    for key, lbl, col, mk in [
        ("k_eff", "$k_{eff}^*(\\varepsilon, \\lambda)$", "#1F77B4", "o"),
        ("K_star", "$K^*(\\varepsilon, \\lambda)$", "#FF7F0E", "s"),
        ("Nu_Dh", "$Nu_{D_h}(\\varepsilon, \\lambda, Re, Pr)$", "#2CA02C", "^"),
    ]:
        pf = sorted(disc["pareto"][key], key=lambda x: x["complexity"])
        comps, errs = [], []
        best_so_far = 1.05
        for p in pf:
            err = max(1.0 - p["R2_train"], 1e-4)
            if err < best_so_far:
                best_so_far = err
                comps.append(p["complexity"])
                errs.append(err)
        ax1.plot(comps, errs, marker=mk, lw=2.0, ms=6.5, color=col, label=lbl)

    ax1.set_yscale("log")
    ax1.set_ylim(1e-3, 1.5)
    ax1.set_xlabel("Symbolic Expression Tree Complexity $C(\\mathcal{T})$ [-]")
    ax1.set_ylabel("Unexplained Variance $1 - R^2$ [log scale]")
    ax1.set_title("(a) PCSR Accuracy–Complexity Pareto Fronts", fontweight="bold")
    ax1.grid(True, which="both", ls="--", alpha=0.4)
    ax1.legend(loc="upper right")

    # (b) Zero-Shot Invariant Law Parity on G-P + Unseen Schwarz-Diamond & Gyroid-Diamond (OOD)
    inv_info = disc["equations"]["K_invariant_ood"]
    c0, c1, c2 = inv_info["c0"], inv_info["c1"], inv_info.get("c2", 3.0)
    gp = df_rve[df_rve["family"] == "GP"]
    ood_d = df_rve[df_rve["family"] == "D"]
    ood_gd = df_rve[df_rve["family"] == "GD"]

    for sub, lbl, col, mk, sz in [
        (gp, "G–P Hybrids (Training Family)", "#4E79A7", "o", 42),
        (ood_gd, "Gyroid–Diamond Hybrid (Zero-Shot OOD)", "#F28E2B", "D", 68),
        (ood_d, "Pure Schwarz-Diamond (Zero-Shot OOD)", "#E15759", "*", 115),
    ]:
        pred_k = c0 * (sub["porosity"] ** c2) * (sub["constriction"] ** c1) / (sub["av_star"] ** 2)
        ax2.scatter(sub["K_darcy_star"] * 1e3, pred_k * 1e3, color=col, marker=mk, s=sz,
                    edgecolor="black", lw=0.6, label=lbl, zorder=4)

    kmax = float(df_rve["K_darcy_star"].max()) * 1e3 * 1.12
    ax2.plot([0, kmax], [0, kmax], "k--", lw=1.3, label="1:1 Exact Parity")
    ax2.set_xlim(0, kmax)
    ax2.set_ylim(0, kmax)
    ax2.set_xlabel("3D TRT-LBM Permeability $K^*$ [$\\times 10^{-3}$]")
    ax2.set_ylabel("Invariant Symbolic Law Prediction $K_{inv}^*$ [$\\times 10^{-3}$]")
    ax2.set_title(f"(b) Zero-Shot Transfer to Diamond TPMS (MAPE = {inv_info['ood_mape_pct']:.1f}%)", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(fontsize=7.6, loc="upper left")

    fig.savefig("figures/fig6_sr_pareto_and_ood.png")
    plt.close(fig)
    print("Saved figures/fig6_sr_pareto_and_ood.png")


def plot_fig7_graded_hx_optimization():
    with open("results/pcsr_and_hx_results.json") as f:
        res = json.load(f)
    hx = res["graded_hx_optimization"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), constrained_layout=True)

    cloud = hx["design_cloud_sample"]
    ax1.scatter([c["dP_Pa"] for c in cloud], [c["Q_W"] for c in cloud],
                c=[c["eps_mean"] for c in cloud], cmap="Blues", s=14, alpha=0.55, label="5,000 Graded HX Candidates")

    b_p = hx["baselines_eps068"]["primitive"]
    b_h = hx["baselines_eps068"]["hybrid_50"]
    b_g = hx["baselines_eps068"]["gyroid"]
    opt = hx["optimal_constrained"]
    sc = hx["supercell_3d_verification"]
    dp_3d_equiv = opt["dP_Pa"] * (sc["dP_3d_lbm_Pa"] / max(sc["dP_pcsr_integral_Pa"], 1e-9))

    ax1.scatter(b_p["dP_Pa"], b_p["Q_W"], color="#D62728", marker="s", s=95, edgecolor="black", zorder=5, label="Uniform Primitive ($\\bar{\\varepsilon}=0.75$)")
    ax1.scatter(b_h["dP_Pa"], b_h["Q_W"], color="#FF7F0E", marker="D", s=90, edgecolor="black", zorder=5, label="Uniform Hybrid-50 ($\\bar{\\varepsilon}=0.75$)")
    ax1.scatter(b_g["dP_Pa"], b_g["Q_W"], color="#1F77B4", marker="^", s=105, edgecolor="black", zorder=5, label="Uniform Gyroid ($\\bar{\\varepsilon}=0.75$)")
    ax1.scatter(opt["dP_Pa"], opt["Q_W"], color="#2CA02C", marker="*", s=210, edgecolor="black", zorder=6,
                label="PCSR-Optimal Graded HX")
    ax1.scatter(dp_3d_equiv, opt["Q_W"], facecolors="none", edgecolors="#B71C1C", marker="o", s=190, lw=2.0, zorder=7,
                label=f"3D Supercell LBM (+{sc['rel_err_pct']:.1f}% vs. 1D PCSR)")
    ax1.set_xlim(0.95, 4.8)

    ax1.set_xlabel("Core Pressure Drop $\\Delta P$ [Pa]")
    ax1.set_ylabel("Heat Rejection Rate $Q$ [W]")
    ax1.set_title("(a) Inverse Design over 5,000 Graded Hybrid HX Cores", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(fontsize=7.3, loc="lower right")

    x_n = np.array(hx["x_norm"])
    ax2_r = ax2.twinx()
    l1, = ax2.plot(x_n, opt["eps_prof"], color="#1F77B4", lw=2.4, label="Optimal Porosity $\\varepsilon(x)$ (left)")
    ax2.axhline(0.75, color="#1F77B4", ls=":", lw=1.1, label="Mean Porosity $\\bar{\\varepsilon}=0.75$")
    l2, = ax2_r.plot(x_n, opt["lam_prof"], color="#2CA02C", lw=2.4, ls="--", label="Hybrid Weight $\\lambda(x)$ (right)")

    ax2.set_xlabel("Dimensionless Axial Coordinate $x / L_{HX}$ [-]")
    ax2.set_ylabel("Local Porosity $\\varepsilon(x)$ [-]", color="#1F77B4")
    ax2_r.set_ylabel("Hybridization $\\lambda(x)$ [$0=$Gyroid, $1=$Primitive]", color="#1B5E20")
    ax2.set_ylim(0.45, 0.90)
    ax2_r.set_ylim(-0.05, 1.05)
    ax2.set_title("(b) Optimal Axial Porosity & Topology Grading Profiles", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(handles=[l1, l2], loc="upper right", fontsize=7.8)

    fig.savefig("figures/fig7_graded_hx_optimization.png")
    plt.close(fig)
    print("Saved figures/fig7_graded_hx_optimization.png")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    plot_fig1_tpms_morphing_3d()
    plot_fig2_validation_3d()
    plot_fig3_pore_scale_3d_slices()
    plot_fig4_homogenized_surfaces()
    plot_fig5_physics_extrapolation_audit()
    plot_fig6_sr_pareto_and_ood()
    plot_fig7_graded_hx_optimization()
    print("All 7 publication-grade TPMS figures generated successfully!")
