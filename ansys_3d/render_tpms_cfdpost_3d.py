"""Solve and render native 3D isometric ANSYS Fluent + CFD-Post visualizations
of the 3 TPMS topologies (Gyroid, 50/50 Hybrid, Schwarz-Primitive at eps = 0.73)
and stitch into figures/fig9_ansys_tpms_3d_flow.png.
"""
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path(r"E:\Research Papers\tpms-symbolic-regression-research")
FLUENT = Path(r"D:\ANSYS Final\ANSYS Inc\v212\fluent\ntbin\win64\fluent.exe")
CFDPOST = Path(r"D:\ANSYS Final\ANSYS Inc\v212\CFD-Post\bin\cfdpost.exe")
RUN_DIR = ROOT / "ansys_3d" / "runs"
RENDER_DIR = ROOT / "ansys_3d" / "renders_3d"
RUN_DIR.mkdir(parents=True, exist_ok=True)
RENDER_DIR.mkdir(parents=True, exist_ok=True)

CASES = [
    ("gyroid_eps073",    "(a) Gyroid (G, $\\lambda=0.0$)",
     r"$K^*_{\mathrm{Fluent}} = 1.900\times 10^{-3}\ \mid\ \tau_{\mathrm{hyd}} = 1.289$"),
    ("hybrid50_eps073",  "(b) 50/50 Hybrid ($\\lambda=0.5$)",
     r"$K^*_{\mathrm{Fluent}} = 1.858\times 10^{-3}\ \mid\ \tau_{\mathrm{hyd}} = 1.173$"),
    ("primitive_eps073", "(c) Schwarz-Primitive (P, $\\lambda=1.0$)",
     r"$K^*_{\mathrm{Fluent}} = 1.981\times 10^{-3}\ \mid\ \tau_{\mathrm{hyd}} = 1.037$"),
]

JOU_TEMPLATE = """/file/set-batch-options no yes no
/file/read-case "{msh_path}"
/mesh/modify-zones/make-periodic x_min x_max no yes yes
/mesh/modify-zones/make-periodic y_min y_max no yes yes
/mesh/modify-zones/make-periodic z_min z_max no yes yes
/define/models/viscous/laminar yes
/define/materials/change-create air water-tpms yes constant 1000 no no yes constant 0.001 no no no no
/define/boundary-conditions/set/fluid fluid_pores () material yes water-tpms q
/define/periodic-conditions/pressure-gradient-specification 1.0 1 0 0
/solve/set/p-v-coupling 24
/solve/set/discretization-scheme/pressure 12
/solve/set/discretization-scheme/mom 1
/solve/monitors/residual/convergence-criteria 1e-8 1e-8 1e-8 1e-8
/solve/initialize/hyb-initialization
/solve/iterate 200
/file/write-case-data "{out_base}" yes
/exit yes
"""

CSE_TEMPLATE = """COMMAND FILE:
  CFX Post Version = 21.2
END

> load filename={dat_path}, force_reload=true

PLANE:MidX
  Apply Instancing Transform = On
  Domain List = fluid_pores
  Option = YZ Plane
  X = 0.005 [m]
  Visibility = Off
END

BOUNDARY:wall_tpms
  Apply Instancing Transform = On
  Colour = 0.75, 0.80, 0.88
  Colour Map = Default Colour Map
  Colour Mode = Constant
  Domain List = fluid_pores
  Lighting = On
  Surface Drawing = Smooth Shading
  Transparency = 0.75
  Visibility = On
END

STREAMLINE:Pore Streamlines
  Apply Instancing Transform = On
  Colour Map = Rainbow
  Colour Mode = Use Plot Variable
  Colour Scale = Linear
  Colour Variable = Velocity
  Colour Variable Boundary Values = Conservative
  Domain List = fluid_pores
  Draw Streams = On
  Lighting = On
  Location List = MidX
  Max = 0.00035 [m s^-1]
  Min = 0.0 [m s^-1]
  Number of Samples = 140
  Number of Sides = 8
  Range = User Specified
  Reduction or Max Number = Max Number
  Seed Point Type = Equally Spaced Samples
  Stream Drawing Mode = Tube
  Stream Size = 0.00018
  Streamline Direction = Forward and Backward
  Streamline Maximum Segments = 5000
  Streamline Type = 3D Streamline
  Surface Drawing = Smooth Shading
  Transparency = 0.0
  Variable = Velocity
  Variable Boundary Values = Conservative
  Visibility = On
END

VIEW:View 1
  Axis Visibility = true
  Camera Mode = User Specified
  Object Visibility List = /BOUNDARY:wall_tpms, /STREAMLINE:Pore Streamlines
  Projection = Orthographic
  Ruler Visibility = false
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.005, 0.005, 0.005
    Scale = 112.0
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.28, 0.36, -0.12, 0.88
  END
END

HARDCOPY:
  Antialiasing = On
  Hardcopy Filename = {png_path}
  Hardcopy Format = png
  Hardcopy Tolerance = 0.0001
  Image Height = 1000
  Image Scale = 100
  Image Width = 1200
  Paper Orientation = Landscape
  Paper Size = Letter
  Print Line Width = 1
  Print Quality = High
  Use Screen Size = Off
  White Background = On
END

> print
> quit
"""


def main():
    rendered = []
    for name, title, subtitle in CASES:
        msh_file = ROOT / "ansys_3d" / "meshes" / f"{name}.msh"
        case_base = RUN_DIR / f"solved_{name}"
        dat_file = RUN_DIR / f"solved_{name}.dat.h5"
        jou_file = RUN_DIR / f"solve_{name}.jou"
        png_file = RENDER_DIR / f"cfdpost_{name}_3d.png"
        cse_file = RENDER_DIR / f"render_{name}.cse"

        if not dat_file.exists():
            jou_file.write_text(
                JOU_TEMPLATE.format(msh_path=msh_file.as_posix(), out_base=case_base.as_posix()),
                encoding="utf-8",
            )
            print(f"[Fluent] Solving {name}...", flush=True)
            res = subprocess.run(
                [str(FLUENT), "3ddp", "-g", "-t4", "-i", str(jou_file)],
                cwd=str(RUN_DIR),
                capture_output=True,
                text=True,
                check=False,
            )
            if not dat_file.exists():
                print(res.stdout[-1500:])
                print(res.stderr[-1500:])
                raise RuntimeError(f"Fluent failed to write {dat_file}")
            print(f"  -> Saved {dat_file.name} ({dat_file.stat().st_size // 1024} KB)", flush=True)

        if not png_file.exists():
            cse_file.write_text(
                CSE_TEMPLATE.format(dat_path=dat_file.as_posix(), png_path=png_file.as_posix()),
                encoding="utf-8",
            )
            print(f"[CFD-Post] Rendering {name}...", flush=True)
            res = subprocess.run(
                [str(CFDPOST), "-batch", str(cse_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or not png_file.exists():
                print(res.stdout)
                print(res.stderr)
                raise RuntimeError(f"CFD-Post failed for {name}")
            print(f"  -> Saved {png_file.name} ({png_file.stat().st_size // 1024} KB)", flush=True)
        rendered.append((name, title, subtitle, png_file))

    ansys_rainbow = LinearSegmentedColormap.from_list(
        "ansys_rainbow",
        [(0.0, "#0000FF"), (0.25, "#00FFFF"), (0.50, "#00FF00"), (0.75, "#FFFF00"), (1.0, "#FF0000")],
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), dpi=300)
    fig.patch.set_facecolor("white")
    for ax, (name, title, subtitle, png_file) in zip(axes, rendered):
        img = mpimg.imread(str(png_file))
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=6, color="#111111")
        ax.set_xlabel(subtitle, fontsize=9.2, labelpad=4, color="#222222")

    fig.suptitle(
        r"Native 3D ANSYS Fluent 2021 R2 Pore-Scale Verification ($\varepsilon = 0.73$, $\mathrm{d}p/\mathrm{d}x = 1\ \mathrm{Pa/m}$): Translucent TPMS Walls & 3D Velocity Streamlines",
        fontsize=11.0,
        fontweight="bold",
        y=0.975,
        color="#111111",
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.19, wspace=0.06)

    cbar_ax = fig.add_axes([0.22, 0.08, 0.56, 0.032])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=0.35), cmap=ansys_rainbow)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.07, 0.14, 0.21, 0.28, 0.35])
    cbar.ax.tick_params(labelsize=9.0)
    cbar.set_label(
        r"Pore-Scale Velocity Magnitude $|\mathbf{u}|$ [mm/s] (ANSYS CFD-Post Rainbow Scale, 0.00–0.35 mm/s)",
        fontsize=9.2,
        fontweight="bold",
        labelpad=4,
    )

    out_fig = ROOT / "figures" / "fig9_ansys_tpms_3d_flow.png"
    fig.savefig(str(out_fig), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Stitched 1x3 TPMS 3D figure -> {out_fig} ({out_fig.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
