# SimVascular × CRIMSON 3D Human Blood Flow Cloud Benchmark (`simvascular-blood-cloud`)

Head-to-head 3D cardiovascular hemodynamics simulation running **BOTH** leading open-source finite-element vascular solvers — **SimVascular (`svMultiPhysics 1.0`)** and **CRIMSON (`CRIMSONFlowsolver`)** — on the **exact same 34,320-element 3D tetrahedral arterial mesh** on 12-core serverless MPI (**Modal**), with edge caching and synchronized dual-viewport 3D WebGL visualization (**Cloudflare Workers + KV + `@kitware/vtk.js`**).

- **Live Web App**: https://simvascular-blood-cloud.ibalamayaka.workers.dev
- **Modal 12-Core Dual-Solver Endpoint**: `https://ibalamayaka-debug--simvascular-blood-3d-fastapi-app.us-east.modal.run`

## Dual-Solver Cloud Architecture

1. **SimVascular (`svMultiPhysics 1.0`)**:
   - Official `simvascular/solver:latest` 12-core OpenMPI + PETSc/`fsils` VMS finite-element Navier-Stokes solver.
   - Supports full 5-parameter **Carreau-Yasuda non-Newtonian shear-thinning human blood** ($\mu_\infty=3.45\text{ mPa}\cdot\text{s}, \mu_0=56\text{ mPa}\cdot\text{s}, \lambda=1.902\text{ s}, n=0.22, a=1.25$) as well as **Newtonian blood** ($\mu=3.5\text{ mPa}\cdot\text{s}$).
2. **CRIMSON (`CRIMSONFlowsolver` + `postsolver -wss`)**:
   - Compiled from [`carthurs/CRIMSONFlowsolver`](https://github.com/carthurs/CRIMSONFlowsolver) (Fortran90/C++ OpenMPI + `memLS` stabilized P1-P1 SUPG/PSPG finite element solver + `libcrimson_solverio.so` PHASTA binary pipeline).
   - Runs on the **identical 34,320-tet mesh**, identical parabolic inflow $Q(t)$, identical blood density ($\rho=1060\text{ kg/m}^3$), and identical downstream Resistance BC ($R_{\text{out}}$), reducing parallel boundary fluxes via `postsolver -wss`.
3. **Interactive Dual-Viewport 3D Web Workbench**:
   - **Split-Screen Synchronized 3D View (`⚖️ 双引擎同屏 3D`)**: Left viewport renders SimVascular, Right viewport renders CRIMSON under a **shared physical colorbar scale** (`WSS_pa`, `U_mag`, `p_mmhg`, `mu_mpas`) with synchronized 3D lumen cutaway, opacity, camera presets, and pulsing 3D blood streamlines.
   - **Overlaid Clinical Curves & Benchmark Table**: Compares axial arterial pressure $P(x)$ [mmHg], circumferential Wall Shear Stress $\text{WSS}(x)$ [Pa], radial velocity profile $u(r)/U_{\max}$, trans-lesion $\Delta P$, `FFR`, $U_{\max}$, $\text{WSS}_{\max}$, and MPI wall-clock solve times with relative $\Delta\%$.
