"""
3D Triply-Periodic Orthogonal HEX8 Mesh Generator for ANSYS Fluent 2021 R2
matching the exact 3D TPMS pore-scale RVE geometry in src/tpms_geometry.py.

Every boundary face on x=0/L, y=0/L, z=0/L is classified with exact periodic
neighbor logic (matching LBM halfway bounce-back):
  - If periodic neighbor is fluid -> paired periodic shadow zones (x_min/x_max, y_min/y_max, z_min/z_max)
  - If periodic neighbor is solid -> no-slip TPMS wall (wall_tpms)
This guarantees 100% exact 1-to-1 face matching for Fluent `/mesh/modify-zones/make-periodic`.
"""

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np


RMS_G = np.sqrt(0.75)
RMS_P = np.sqrt(1.5)


def eval_gp_tpms(n_grid: int, porosity: float, lambda_hyb: float) -> Tuple[np.ndarray, float, float]:
    pts = (np.arange(n_grid) + 0.5) / n_grid
    X, Y, Z = np.meshgrid(pts, pts, pts, indexing="ij")
    two_pi = 2.0 * np.pi
    sx, cx = np.sin(two_pi * X), np.cos(two_pi * X)
    sy, cy = np.sin(two_pi * Y), np.cos(two_pi * Y)
    sz, cz = np.sin(two_pi * Z), np.cos(two_pi * Z)

    phi_G = (sx * cy + sy * cz + sz * cx) / RMS_G
    phi_P = (cx + cy + cz) / RMS_P
    psi = (1.0 - lambda_hyb) * phi_G + lambda_hyb * phi_P

    c = float(np.quantile(np.abs(psi), 1.0 - porosity))
    fluid_mask = np.abs(psi) > c
    eps_actual = float(np.mean(fluid_mask))
    return fluid_mask, eps_actual, c


def write_tpms_fluent_msh(
    out_path: str,
    fluid_mask: np.ndarray,
    L_m: float = 0.010,
) -> Dict[str, object]:
    """
    Build 3D orthogonal HEX8 fluid-pore mesh and write native ANSYS Fluent ASCII .msh.
    All faces are oriented with Fluent's strict RHR convention (normal points INTO c0,
    or from c1 -> c0 for interior faces).
    """
    N = fluid_mask.shape[0]
    dx = L_m / N

    # Assign 1-based cell IDs to fluid voxels
    cell_id = np.zeros((N, N, N), dtype=np.int32)
    fluid_ijk = np.argwhere(fluid_mask)
    n_cells = len(fluid_ijk)
    cell_id[fluid_mask] = np.arange(1, n_cells + 1, dtype=np.int32)

    # Collect used corner nodes (i in 0..N, j in 0..N, k in 0..N)
    node_used = np.zeros((N + 1, N + 1, N + 1), dtype=bool)
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                node_used[di:N + di, dj:N + dj, dk:N + dk] |= fluid_mask

    node_id = np.zeros((N + 1, N + 1, N + 1), dtype=np.int32)
    used_ijk = np.argwhere(node_used)
    n_nodes = len(used_ijk)
    node_id[node_used] = np.arange(1, n_nodes + 1, dtype=np.int32)
    nodes_xyz = used_ijk.astype(np.float64) * dx

    # Face buckets: (n0, n1, n2, n3, c0, c1) with RHR normal pointing INTO c0 (from c1 -> c0)
    interior_fluid: List[Tuple[int, int, int, int, int, int]] = []
    wall_tpms: List[Tuple[int, int, int, int, int, int]] = []
    x_min_f: List[Tuple[int, int, int, int, int, int]] = []
    x_max_f: List[Tuple[int, int, int, int, int, int]] = []
    y_min_f: List[Tuple[int, int, int, int, int, int]] = []
    y_max_f: List[Tuple[int, int, int, int, int, int]] = []
    z_min_f: List[Tuple[int, int, int, int, int, int]] = []
    z_max_f: List[Tuple[int, int, int, int, int, int]] = []

    # Helper: for a voxel (i, j, k), outward normals are:
    #   +x face (at i+1): outward = +x -> inward to c0 = -x -> quad ((i+1,j,k), (i+1,j,k+1), (i+1,j+1,k+1), (i+1,j+1,k))
    #   -x face (at i)  : outward = -x -> inward to c0 = +x -> quad ((i,j,k), (i,j+1,k), (i,j+1,k+1), (i,j,k+1))
    #   +y face (at j+1): outward = +y -> inward to c0 = -y -> quad ((i,j+1,k), (i+1,j+1,k), (i+1,j+1,k+1), (i,j+1,k+1))
    #   -y face (at j)  : outward = -y -> inward to c0 = +y -> quad ((i,j,k), (i,j,k+1), (i+1,j,k+1), (i+1,j,k))
    #   +z face (at k+1): outward = +z -> inward to c0 = -z -> quad ((i,j,k+1), (i,j+1,k+1), (i+1,j+1,k+1), (i+1,j,k+1))
    #   -z face (at k)  : outward = -z -> inward to c0 = +z -> quad ((i,j,k), (i+1,j,k), (i+1,j+1,k), (i,j+1,k))

    # 1. X-faces (i = 0 .. N)
    for i in range(N + 1):
        for j in range(N):
            for k in range(N):
                n00 = int(node_id[i, j, k])
                n10 = int(node_id[i, j + 1, k])
                n11 = int(node_id[i, j + 1, k + 1])
                n01 = int(node_id[i, j, k + 1])
                if i == 0:
                    c_r = int(cell_id[0, j, k])
                    if c_r > 0:
                        # Normal +x points into c_r
                        if fluid_mask[N - 1, j, k]:
                            x_min_f.append((n00, n10, n11, n01, c_r, 0))
                        else:
                            wall_tpms.append((n00, n10, n11, n01, c_r, 0))
                elif i == N:
                    c_l = int(cell_id[N - 1, j, k])
                    if c_l > 0:
                        # Normal -x points into c_l
                        if fluid_mask[0, j, k]:
                            x_max_f.append((n00, n01, n11, n10, c_l, 0))
                        else:
                            wall_tpms.append((n00, n01, n11, n10, c_l, 0))
                else:
                    c_l = int(cell_id[i - 1, j, k])
                    c_r = int(cell_id[i, j, k])
                    if c_l > 0 and c_r > 0:
                        # Normal +x points from c_l (c1) into c_r (c0)
                        interior_fluid.append((n00, n10, n11, n01, c_r, c_l))
                    elif c_r > 0:
                        wall_tpms.append((n00, n10, n11, n01, c_r, 0))
                    elif c_l > 0:
                        wall_tpms.append((n00, n01, n11, n10, c_l, 0))

    # 2. Y-faces (j = 0 .. N)
    for j in range(N + 1):
        for i in range(N):
            for k in range(N):
                n00 = int(node_id[i, j, k])
                n10 = int(node_id[i + 1, j, k])
                n11 = int(node_id[i + 1, j, k + 1])
                n01 = int(node_id[i, j, k + 1])
                if j == 0:
                    c_r = int(cell_id[i, 0, k])
                    if c_r > 0:
                        # Normal +y points into c_r: (n00, n01, n11, n10) -> (0,0,1) x (1,0,0) = (0,1,0)
                        if fluid_mask[i, N - 1, k]:
                            y_min_f.append((n00, n01, n11, n10, c_r, 0))
                        else:
                            wall_tpms.append((n00, n01, n11, n10, c_r, 0))
                elif j == N:
                    c_l = int(cell_id[i, N - 1, k])
                    if c_l > 0:
                        # Normal -y points into c_l: (n00, n10, n11, n01)
                        if fluid_mask[i, 0, k]:
                            y_max_f.append((n00, n10, n11, n01, c_l, 0))
                        else:
                            wall_tpms.append((n00, n10, n11, n01, c_l, 0))
                else:
                    c_l = int(cell_id[i, j - 1, k])
                    c_r = int(cell_id[i, j, k])
                    if c_l > 0 and c_r > 0:
                        interior_fluid.append((n00, n01, n11, n10, c_r, c_l))
                    elif c_r > 0:
                        wall_tpms.append((n00, n01, n11, n10, c_r, 0))
                    elif c_l > 0:
                        wall_tpms.append((n00, n10, n11, n01, c_l, 0))

    # 3. Z-faces (k = 0 .. N)
    for k in range(N + 1):
        for i in range(N):
            for j in range(N):
                n00 = int(node_id[i, j, k])
                n10 = int(node_id[i + 1, j, k])
                n11 = int(node_id[i + 1, j + 1, k])
                n01 = int(node_id[i, j + 1, k])
                if k == 0:
                    c_r = int(cell_id[i, j, 0])
                    if c_r > 0:
                        # Normal +z points into c_r: (n00, n10, n11, n01) -> (1,0,0) x (0,1,0) = (0,0,1)
                        if fluid_mask[i, j, N - 1]:
                            z_min_f.append((n00, n10, n11, n01, c_r, 0))
                        else:
                            wall_tpms.append((n00, n10, n11, n01, c_r, 0))
                elif k == N:
                    c_l = int(cell_id[i, j, N - 1])
                    if c_l > 0:
                        # Normal -z points into c_l: (n00, n01, n11, n10)
                        if fluid_mask[i, j, 0]:
                            z_max_f.append((n00, n01, n11, n10, c_l, 0))
                        else:
                            wall_tpms.append((n00, n01, n11, n10, c_l, 0))
                else:
                    c_l = int(cell_id[i, j, k - 1])
                    c_r = int(cell_id[i, j, k])
                    if c_l > 0 and c_r > 0:
                        interior_fluid.append((n00, n10, n11, n01, c_r, c_l))
                    elif c_r > 0:
                        wall_tpms.append((n00, n10, n11, n01, c_r, 0))
                    elif c_l > 0:
                        wall_tpms.append((n00, n01, n11, n10, c_l, 0))

    assert len(x_min_f) == len(x_max_f), f"Periodic x mismatch: {len(x_min_f)} vs {len(x_max_f)}"
    assert len(y_min_f) == len(y_max_f), f"Periodic y mismatch: {len(y_min_f)} vs {len(y_max_f)}"
    assert len(z_min_f) == len(z_max_f), f"Periodic z mismatch: {len(z_min_f)} vs {len(z_max_f)}"

    face_zones = [
        (10, "interior", "interior_fluid", 2, 4, interior_fluid),
        (12, "wall", "wall_tpms", 3, 4, wall_tpms),
        (20, "wall", "x_min", 3, 4, x_min_f),
        (21, "wall", "x_max", 3, 4, x_max_f),
        (22, "wall", "y_min", 3, 4, y_min_f),
        (23, "wall", "y_max", 3, 4, y_max_f),
        (24, "wall", "z_min", 3, 4, z_min_f),
        (25, "wall", "z_max", 3, 4, z_max_f),
    ]
    total_faces = sum(len(fz[5]) for fz in face_zones)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as f:
        f.write('(0 "ANSYS Fluent 3D Triply-Periodic TPMS Pore Mesh")\n')
        f.write("(2 3)\n")
        f.write(f"(10 (0 1 {n_nodes:x} 0 3))\n")
        f.write(f"(10 (1 1 {n_nodes:x} 1 3)(\n")
        for x, y, z in nodes_xyz:
            f.write(f"{x:.8e} {y:.8e} {z:.8e}\n")
        f.write("))\n")
        # Cell zone 2 = active fluid HEX8 (element-type 4)
        f.write(f"(12 (0 1 {n_cells:x} 0))\n")
        f.write(f"(12 (2 1 {n_cells:x} 1 4))\n")
        f.write(f"(13 (0 1 {total_faces:x} 0))\n")
        cursor = 1
        for zid, _, _, bc_type, ftype, flist in face_zones:
            if not flist:
                continue
            f_end = cursor + len(flist) - 1
            f.write(f"(13 ({zid:x} {cursor:x} {f_end:x} {bc_type:x} {ftype:x})(\n")
            for n0, n1, n2, n3, c0, c1 in flist:
                f.write(f"{n0:x} {n1:x} {n2:x} {n3:x} {c0:x} {c1:x}\n")
            f.write("))\n")
            cursor = f_end + 1
        f.write("(45 (2 fluid fluid_pores)())\n")
        for zid, ztype, zname, _, _, flist in face_zones:
            if flist:
                f.write(f"(45 ({zid} {ztype} {zname})())\n")

    return {
        "n_grid": N,
        "L_m": L_m,
        "n_nodes": n_nodes,
        "n_fluid_cells": n_cells,
        "n_total_faces": total_faces,
        "n_x_periodic": len(x_min_f),
        "n_y_periodic": len(y_min_f),
        "n_z_periodic": len(z_min_f),
        "n_wall_faces": len(wall_tpms),
    }


def main():
    cases = [
        ("gyroid_eps066",    0.0, 0.66),
        ("hybrid50_eps066",  0.5, 0.66),
        ("primitive_eps066", 1.0, 0.66),
        ("gyroid_eps073",    0.0, 0.73),
        ("hybrid50_eps073",  0.5, 0.73),
        ("primitive_eps073", 1.0, 0.73),
    ]
    out_root = "ansys_3d/meshes"
    for name, lam, eps in cases:
        t0 = time.time()
        fmask, eps_act, c_thr = eval_gp_tpms(32, eps, lam)
        msh_path = os.path.join(out_root, f"{name}.msh")
        meta = write_tpms_fluent_msh(msh_path, fmask, L_m=0.010)
        meta.update({"case": name, "lambda_hyb": lam, "porosity_target": eps, "porosity_actual": eps_act, "c_threshold": c_thr})
        with open(os.path.join(out_root, f"{name}_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(
            f"[{name}] eps={eps_act:.4f}, cells={meta['n_fluid_cells']:,}, "
            f"periodic(x/y/z)={meta['n_x_periodic']}/{meta['n_y_periodic']}/{meta['n_z_periodic']} "
            f"({time.time()-t0:.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
