# 3D Human Blood Flow Hemodynamics Cloud Workbench (`simvascular-blood-cloud`)

Interactive 3D cardiovascular blood flow simulation powered by **SimVascular (`svMultiPhysics` 1.0)** on 12-core serverless MPI (**Modal**) with edge caching and interactive WebGL visualization (**Cloudflare Workers + KV + `@kitware/vtk.js`**).

## Features

- **Genuine SimVascular Finite Element Solver (`svMultiPhysics`)**:
  - Runs 12-core OpenMPI + PETSc stabilized finite-element Navier-Stokes (`simvascular/solver:latest`) on boundary-layer-clustered 3D tetrahedral vascular meshes (`34,320` 3D elements).
  - Supports **Carreau-Yasuda non-Newtonian shear-thinning human blood rheology** ($\mu_\infty = 3.45\text{ mPa}\cdot\text{s}$, $\mu_0 = 56\text{ mPa}\cdot\text{s}$, $\lambda = 1.902\text{ s}$, $n = 0.22$, $a = 1.25$, $\rho = 1060\text{ kg/m}^3$) and **Newtonian blood** ($\mu = 3.5\text{ mPa}\cdot\text{s}$).
  - Physiological parabolic inflow + downstream vascular **Neumann Resistance BC** calibrated to distal arterial blood pressure (`mmHg`).
- **Three 3D Vascular Pathologies**:
  1. **Arterial Plaque Stenosis (`stenosis`)** — e.g. Carotid / Coronary LAD plaque stenosis (`0%–75%`), resolving trans-stenotic pressure drop ($\Delta P$, `FFR = Pd/Pa`), peak jet velocity, throat Wall Shear Stress (`WSS`) spike, and post-stenotic low-WSS separation.
  2. **Fusiform Arterial Aneurysm (`aneurysm`)** — e.g. Abdominal Aortic Aneurysm (`AAA`), resolving slow vortex recirculation, elevated blood viscosity, and low-WSS stagnation inside the aneurysm sac.
  3. **90° Curved Arterial Arch (`curved`)** — resolving Dean secondary flow skewness and inner/outer curvature WSS asymmetry.
- **Interactive Multi-Layer 3D VTK.js Web Viewer**:
  - Color 3D arterial wall and lumen slices by **Wall Shear Stress (`WSS_pa`)**, **3D Blood Velocity (`U_mag`)**, **Arterial Pressure (`p_mmhg`)**, or **Apparent Blood Viscosity (`mu_mpas`)**.
  - **3D Lumen Cutaway** toggle, wall opacity slider, longitudinal center cut, 5 axial cross-section rings, animated pulsing 3D blood streamlines, and quantitative axial/radial clinical plots.

## Architecture & Deployment

- **Modal Cloud Compute**: `modal deploy compute/modal_app.py`
- **Cloudflare Workers + KV (`cf` CLI)**:
  ```bash
  npm run build
  npm run deploy
  ```
