"""
Verification & Validation (V&V) Suite for 3D Periodic TPMS RVE Solvers.

Benchmarks:
  1. 3D Thermal Conduction Homogenization vs. Exact Voigt (parallel) & Reuss (series) laminates
  2. 3D D3Q19 TRT LBM Permeability vs. Exact Planar Poiseuille Slit (K* = eps^3 / 12)
     and Exact 3D Square Duct Boussinesq Series (K* = 0.03514425 * eps^2)
  3. 3D Pore-Scale Convective Heat Transfer vs. Exact Shah & London Parallel-Plate Nu_Dh = 140/17 = 8.2353
  4. 3-Level 3D RVE Grid Independence Study (32^3, 48^3, 64^3 voxels) & Roache GCI on Hybrid G-P TPMS
"""

import json
import os
import sys
import time
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.rve_solvers import (
    solve_convective_nusselt_3d,
    solve_effective_conductivity_3d,
    solve_navier_stokes_lbm_3d,
)
from src.tpms_geometry import build_tpms_rve


def validate_thermal_laminates():
    print("=== 1. 3D Thermal Homogenization Validation: Voigt & Reuss Laminates ===")
    N = 40
    kappa_f = 0.02
    solid = np.zeros((N, N, N), dtype=bool)
    solid[:, :16, :] = True  # solid along y in [0, 16), fluid in [16, 40) -> eps = 0.60
    eps = 1.0 - float(np.mean(solid))

    # Direction x (0) is parallel to slabs -> Voigt exact
    res_par = solve_effective_conductivity_3d(solid, kappa_f=kappa_f, direction=0)
    k_voigt = (1.0 - eps) + eps * kappa_f
    err_par = 100.0 * abs(res_par["k_eff_star"] - k_voigt) / k_voigt

    # Direction y (1) is perpendicular to slabs -> Reuss exact
    res_ser = solve_effective_conductivity_3d(solid, kappa_f=kappa_f, direction=1)
    k_reuss = 1.0 / ((1.0 - eps) / 1.0 + eps / kappa_f)
    err_ser = 100.0 * abs(res_ser["k_eff_star"] - k_reuss) / k_reuss

    print(f"  Voigt (parallel) : num={res_par['k_eff_star']:.6f} vs exact={k_voigt:.6f} | err={err_par:.4f}%")
    print(f"  Reuss (series)   : num={res_ser['k_eff_star']:.6f} vs exact={k_reuss:.6f} | err={err_ser:.4f}%")
    return {
        "voigt_num": res_par["k_eff_star"],
        "voigt_exact": k_voigt,
        "voigt_err_pct": err_par,
        "reuss_num": res_ser["k_eff_star"],
        "reuss_exact": k_reuss,
        "reuss_err_pct": err_ser,
    }


def validate_lbm_and_nusselt():
    print("\n=== 2. 3D D3Q19 TRT LBM & Convection Validation: Planar Slit & 3D Square Duct ===")
    N = 40
    # A. Planar slit of fluid height 24/40 (eps = 0.60), walls along z
    solid_slit = np.ones((N, N, N), dtype=bool)
    solid_slit[:, :, 8:32] = False
    eps_slit = 1.0 - float(np.mean(solid_slit))
    K_slit_exact = (eps_slit ** 3) / 12.0

    lbm_slit = solve_navier_stokes_lbm_3d(solid_slit, Re_L_target=0.1, K_star_est=K_slit_exact, max_steps=4000, tol=1e-5)
    err_K_slit = 100.0 * abs(lbm_slit["K_app_star"] - K_slit_exact) / K_slit_exact
    print(f"  Planar Slit K*   : LBM={lbm_slit['K_app_star']:.6f} vs Exact={K_slit_exact:.6f} | err={err_K_slit:.2f}% (steps={lbm_slit['steps']})")

    # Planar slit convective Nusselt number: exact av* = 2.0 (two planar walls of area 1x1 per unit cube)
    conv_slit = solve_convective_nusselt_3d(
        solid_slit, lbm_slit["ux_tilde"], lbm_slit["uy_tilde"], lbm_slit["uz_tilde"],
        Re_L=0.1, Pr=6.0, av_star=2.0,
    )
    Nu_slit_exact = 140.0 / 17.0  # 8.235294 (Shah & London, 1978)
    err_Nu_slit = 100.0 * abs(conv_slit["Nu_Dh"] - Nu_slit_exact) / Nu_slit_exact
    print(f"  Planar Slit Nu_Dh: FVM={conv_slit['Nu_Dh']:.4f} vs Exact={Nu_slit_exact:.4f} (140/17) | err={err_Nu_slit:.2f}%")

    # B. 3D Square Duct of fluid width 24x24 inside 40x40 cross-section (eps = (24/40)^2 = 0.36)
    solid_sq = np.ones((N, N, N), dtype=bool)
    solid_sq[:, 8:32, 8:32] = False
    eps_sq = 1.0 - float(np.mean(solid_sq))
    series_sum = sum(np.tanh(n * np.pi / 2.0) / (n ** 5) for n in range(1, 40, 2))
    c_bouss = (1.0 / 12.0) * (1.0 - (192.0 / (np.pi ** 5)) * series_sum)  # 0.03514425
    K_sq_exact = c_bouss * (eps_sq ** 2)

    lbm_sq = solve_navier_stokes_lbm_3d(solid_sq, Re_L_target=0.1, K_star_est=K_sq_exact, max_steps=4000, tol=1e-5)
    err_K_sq = 100.0 * abs(lbm_sq["K_app_star"] - K_sq_exact) / K_sq_exact
    print(f"  3D Square Duct K*: LBM={lbm_sq['K_app_star']:.6f} vs Exact={K_sq_exact:.6f} | err={err_K_sq:.2f}% (steps={lbm_sq['steps']})")

    # 3D Square Duct constant axial wall heat flux with isothermal perimeter (H1): Shah & London exact Nu_H1 = 3.608
    a_side = np.sqrt(eps_sq)  # 0.60
    av_sq = 4.0 * a_side      # perimeter 4*a * length 1 = 2.40
    conv_sq = solve_convective_nusselt_3d(
        solid_sq, lbm_sq["ux_tilde"], lbm_sq["uy_tilde"], lbm_sq["uz_tilde"],
        Re_L=0.1, Pr=6.0, av_star=av_sq,
    )
    Nu_sq_exact = 3.6080  # Shah & London (1978) Table 42, square duct Nu_H1
    err_Nu_sq = 100.0 * abs(conv_sq["Nu_Dh"] - Nu_sq_exact) / Nu_sq_exact
    print(f"  3D Square Nu_H1  : FVM={conv_sq['Nu_Dh']:.4f} vs Exact={Nu_sq_exact:.4f} (Shah-London) | err={err_Nu_sq:.2f}%")

    return {
        "slit_K_lbm": lbm_slit["K_app_star"],
        "slit_K_exact": K_slit_exact,
        "slit_K_err_pct": err_K_slit,
        "slit_Nu_fvm": conv_slit["Nu_Dh"],
        "slit_Nu_exact": Nu_slit_exact,
        "slit_Nu_err_pct": err_Nu_slit,
        "sq_K_lbm": lbm_sq["K_app_star"],
        "sq_K_exact": K_sq_exact,
        "sq_K_err_pct": err_K_sq,
        "sq_Nu_fvm": conv_sq["Nu_Dh"],
        "sq_Nu_exact": Nu_sq_exact,
        "sq_Nu_err_pct": err_Nu_sq,
    }


def roache_gci(f1: float, f2: float, f3: float, r21: float, r32: float) -> Tuple[float, float]:
    eps32 = f3 - f2
    eps21 = f2 - f1
    if abs(eps21) < 1e-12 or abs(eps32) < 1e-12 or (eps32 * eps21 <= 0):
        p = 2.0
    else:
        r = 0.5 * (r21 + r32)
        p = float(np.clip(abs(np.log(abs(eps32 / eps21))) / np.log(r), 0.8, 4.0))
    e21 = abs((f1 - f2) / (abs(f1) + 1e-15))
    gci_pct = 100.0 * 1.25 * e21 / max(r21 ** p - 1.0, 0.1)
    return p, gci_pct


def run_rve_grid_convergence():
    print("\n=== 3. 3D TPMS RVE Grid Independence Study (Hybrid G-P, lambda=0.50, eps=0.70, Re_L=25) ===")
    grids = [32, 48, 64]
    rows = []
    for N in grids:
        t0 = time.time()
        rve = build_tpms_rve(N, porosity=0.70, lambda_hyb=0.50, family="GP")
        th = solve_effective_conductivity_3d(rve["solid_mask"], kappa_f=0.0036)
        lbm0 = solve_navier_stokes_lbm_3d(rve["solid_mask"], Re_L_target=0.2, K_star_est=0.004, max_steps=3000, tol=3e-5)
        lbm25 = solve_navier_stokes_lbm_3d(rve["solid_mask"], Re_L_target=25.0, K_star_est=lbm0["K_app_star"], max_steps=3500, tol=3e-5)
        conv = solve_convective_nusselt_3d(
            rve["solid_mask"], lbm25["ux_tilde"], lbm25["uy_tilde"], lbm25["uz_tilde"],
            Re_L=lbm25["Re_L"], Pr=6.0, av_star=rve["av_star"],
        )
        dt = time.time() - t0
        rec = {
            "N": N,
            "voxels": N ** 3,
            "k_eff_star": th["k_eff_star"],
            "K_darcy_star": lbm0["K_app_star"],
            "Nu_Dh_Re25": conv["Nu_Dh"],
            "time_s": dt,
        }
        rows.append(rec)
        print(
            f"  N={N:2d}^3 ({N**3:6d} vox) | k_eff*={rec['k_eff_star']:.5f} | "
            f"K*={rec['K_darcy_star']*1e3:.4f}e-3 | Nu_Dh(Re=25)={rec['Nu_Dh_Re25']:.3f} | {dt:.1f}s"
        )

    r21 = 64.0 / 48.0
    r32 = 48.0 / 32.0
    gci = {}
    for m in ["k_eff_star", "K_darcy_star", "Nu_Dh_Re25"]:
        p_ord, gci_pct = roache_gci(rows[2][m], rows[1][m], rows[0][m], r21, r32)
        gci[m] = {"order_p": p_ord, "GCI_fine_pct": gci_pct}
        print(f"  GCI_fine ({m:13s}): {gci_pct:.3f}% (apparent order p={p_ord:.2f})")

    return {"levels": rows, "gci": gci}


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = {
        "thermal_laminates": validate_thermal_laminates(),
        "lbm_and_nusselt": validate_lbm_and_nusselt(),
        "rve_grid_independence": run_rve_grid_convergence(),
    }
    with open("results/validation_3d.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/validation_3d.json")
