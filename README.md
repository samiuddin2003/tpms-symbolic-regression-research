# Physics-Constrained Symbolic Regression of Unified Transport Laws for Hybrid and Functionally Graded TPMS Heat Exchangers

[![Elsevier Manuscript](https://img.shields.io/badge/Manuscript-Elsevier%20IJHMT%20PDF-blue)](paper/paper.pdf)
[![3D CAD Meshes](https://img.shields.io/badge/3D%20CAD-Watertight%20.STL%20Meshes-green)](cad/)
[![3D Solvers](https://img.shields.io/badge/Solvers-3D%20FVM%20%2B%20D3Q19%20TRT--LBM%20%2B%20PCSR-orange)](src/)

An open-source computational mechanics and scientific machine learning research repository combining **3D periodic pore-scale homogenization & Two-Relaxation-Time ($\Lambda = 3/16$) Lattice Boltzmann Navier–Stokes simulations** with **Physics-Constrained Symbolic Regression (PCSR)** to discover unified, closed-form dimensionless constitutive laws for **Hybrid (Gyroid–Primitive) and Functionally Graded Triply Periodic Minimal Surface (TPMS) Heat Exchangers**.

---

## Core Scientific Highlights

1. **Verified 3D Periodic Pore-Scale PDE Solvers:**
   * **3D Thermal Homogenization (`FVM + PCG`):** **0.0000% error** against exact Voigt (parallel) and Reuss (series) analytical laminates.
   * **3D Navier–Stokes Flow (`Numba D3Q19 TRT-LBM`, $\Lambda = 3/16$):** **0.02% error** on planar Poiseuille slit permeability and **0.16% error** on 3D square-duct Boussinesq permeability.
   * **3D Convective Heat Transfer (`FVM + BiCGSTAB/GMRES`):** **0.03% error** vs. Shah & London ($140/17 = 8.2353$) planar slit $Nu_{D_h}$ and **0.26% error** vs. 3D square-duct $Nu_{H1}$ ($3.6080$).
2. **Topological Percolation & Permeability Crossover Discovery:**
   * Uncovers and analytically parameterizes the **$\varepsilon_{\text{cross}} \approx 0.70$ permeability crossover** between Gyroid and Schwarz-Primitive sheet networks driven by Primitive's inter-cell window percolation threshold ($\varepsilon_c \approx 0.42$) versus its straight-channel hydraulic advantage at high porosity (+25.3% at $\varepsilon = 0.85$).
3. **Zero Physics-Constraint Violations Across $[0, 1]^2$:**
   * Discovers closed-form equations for specific surface area $a_v^*$, effective thermal conductivity $k_{\text{eff}}^*$, Darcy permeability $K^*$, Forchheimer inertial factor $\beta^*$, and Nusselt number $Nu_{D_h}$ with **0.00% Hashin–Shtrikman variational bound violations** and **0.00% negative-permeability violations** across the entire $\varepsilon \in [0, 1]$ domain—outperforming unconstrained symbolic regression, classical porous-media models, and black-box neural networks on physical extrapolation.
4. **Zero-Shot Transfer & Millisecond Graded HX Inverse Design:**
   * Reformulates permeability via geometric invariants $(\varepsilon, a_v^*, \psi_c)$ for zero-shot prediction on unseen **Schwarz-Diamond** TPMS, and optimizes **5,000 functionally graded hybrid TPMS heat exchangers** in ~2 seconds—verified directly against a **3D pore-resolved $4 \times 1 \times 1$ graded supercell LBM simulation**.

---

## Visual Overview

### Continuous 3D Hybrid & Functionally Graded Sheet-TPMS Architectures
![3D TPMS Morphing and Graded HX Core](figures/fig1_tpms_morphing_3d.png)

### Variational Bound & Extrapolation Audit (PCSR vs. Unconstrained SR vs. Black-Box MLP)
![Physics Extrapolation Audit](figures/fig5_physics_extrapolation_audit.png)

---

## Repository Structure

```text
tpms-symbolic-regression-research/
├── cad/                          # 5 Watertight 3D printable .STL CAD models
│   ├── gyroid_unit_cell.stl
│   ├── hybrid_gp50_unit_cell.stl
│   ├── primitive_unit_cell.stl
│   ├── diamond_unit_cell.stl
│   └── graded_hybrid_hx_core_4x1x1.stl
├── src/                          # 3D RVE PDE solvers, PCSR engine, and HX optimizer
│   ├── tpms_geometry.py          # Implicit level-set RVE & watertight STL generator
│   ├── rve_solvers.py            # 3D thermal FVM, D3Q19 TRT-LBM, & 3D convection FVM
│   ├── validation_3d.py          # Analytical benchmarks & 3-level RVE GCI study
│   ├── generate_dataset.py       # Parallel 40-RVE / 360-state 3D dataset generator
│   ├── symbolic_regression.py    # Evolutionary PCSR engine with Macaulay percolation op
│   ├── run_discovery_and_hx_opt.py # PCSR benchmarks, 5000-HX optimizer & 3D supercell test
│   └── plot_figures_tpms.py      # 7 publication-grade 300 DPI figures
├── results/                      # Full quantitative datasets & discovered equations
│   ├── validation_3d.json
│   ├── tpms_rve_properties.csv
│   ├── tpms_convection_flow.csv
│   └── pcsr_and_hx_results.json
├── figures/                      # All 7 publication-grade 300 DPI figures
└── paper/                        # Elsevier International Journal of Heat and Mass Transfer
    ├── paper.tex
    ├── references.bib
    └── paper.pdf
```

---

## Reproducing All Results

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Export watertight 3D CAD meshes (.STL)
python src/tpms_geometry.py

# 2. Run 3D analytical validation & 3-level RVE grid convergence study
python src/validation_3d.py

# 3. Generate 40-RVE / 360-state 3D pore-scale homogenization dataset
python src/generate_dataset.py

# 4. Run Physics-Constrained Symbolic Regression, Graded HX Optimization & 3D Supercell Verification
python src/run_discovery_and_hx_opt.py

# 5. Generate all 7 publication-grade 300 DPI figures
python src/plot_figures_tpms.py

# 6. Compile Elsevier LaTeX manuscript PDF
cd paper && pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```
