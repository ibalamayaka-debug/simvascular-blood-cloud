"""
Cloud 3D Human Blood Flow Hemodynamics Solver powered by SimVascular (svMultiPhysics 1.0).
Runs 12-Core MPI Parallel Finite Element Navier-Stokes on Modal (`simvascular/solver:latest`):
  - Geometries : Arterial Plaque Stenosis (`stenosis`), Fusiform Aneurysm (`aneurysm`), 90° Curved Arterial Arch (`curved`)
  - Rheology   : Non-Newtonian Carreau-Yasuda Shear-Thinning Blood vs Newtonian Blood (rho = 1060 kg/m^3)
  - Boundary   : Physiological Parabolic Inflow + Downstream Vascular Resistance BC (Distal BP in mmHg)
  - Outputs    : 3D Wall Shear Stress (WSS, Pa), 3D Velocity (m/s), Arterial Pressure (mmHg), Apparent Viscosity (mPa·s),
                 FFR proxy (Pd/Pa), VTPs (wall, slice_long, slice_cross, streamlines) & clinical axial/radial curves.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SV_BIN_CANDIDATES = [
    "/build-petsc/svMultiPhysics-build/bin/svmultiphysics",
    "/build-trilinos/svMultiPhysics-build/bin/svmultiphysics",
    "svmultiphysics",
]
MPIEXEC_CANDIDATES = [
    "/openmpi/bin/mpiexec",
    "/usr/bin/mpiexec",
    "mpiexec",
]

BLOOD_RHO = 1060.0  # kg/m^3
MMHG_TO_PA = 133.322

# Carreau-Yasuda physiological human blood parameters (SI units: Pa·s, s)
CY_MU_INF = 0.00345
CY_MU_0 = 0.056
CY_LAMBDA = 1.902
CY_A = 1.25
CY_N = 0.22
NEWTONIAN_MU = 0.0035


@dataclass(frozen=True)
class BloodSimParams:
    geometry: str = "stenosis"          # stenosis | aneurysm | curved
    diameter_mm: float = 6.5            # Reference vessel diameter D [2.5 .. 25.0 mm]
    severity_pct: float = 55.0          # Stenosis % [0..75] or Aneurysm dilation % [0..90]
    flow_ml_min: float = 400.0          # Volumetric blood flow rate Q [20 .. 6000 mL/min]
    rheology: str = "carreau_yasuda"    # carreau_yasuda | newtonian
    distal_bp_mmhg: float = 85.0        # Downstream reference arterial pressure [40 .. 150 mmHg]

    def normalized(self) -> "BloodSimParams":
        g_raw = str(self.geometry).lower().strip()
        geom = "aneurysm" if g_raw == "aneurysm" else ("curved" if g_raw == "curved" else "stenosis")
        d = round(min(max(float(self.diameter_mm), 2.5), 25.0), 1)
        max_sev = 90.0 if geom == "aneurysm" else 75.0
        sev = float(round(min(max(float(self.severity_pct), 0.0), max_sev)))
        q = float(round(min(max(float(self.flow_ml_min), 20.0), 6000.0)))
        r_raw = str(self.rheology).lower().strip()
        rheo = "newtonian" if r_raw == "newtonian" else "carreau_yasuda"
        bp = float(round(min(max(float(self.distal_bp_mmhg), 40.0), 150.0)))
        return BloodSimParams(
            geometry=geom,
            diameter_mm=d,
            severity_pct=sev,
            flow_ml_min=q,
            rheology=rheo,
            distal_bp_mmhg=bp,
        )

    def case_key(self) -> str:
        p = self.normalized()
        canonical = (
            f"svblood1|g={p.geometry}|d={p.diameter_mm:.1f}|s={p.severity_pct:.0f}|"
            f"q={p.flow_ml_min:.0f}|rh={p.rheology}|bp={p.distal_bp_mmhg:.0f}"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _pick_exec(candidates: List[str]) -> str:
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
        found = shutil.which(c)
        if found:
            return found
    return candidates[-1]


def _poly_to_ascii(poly) -> str:
    import vtk

    w = vtk.vtkXMLPolyDataWriter()
    w.SetWriteToOutputString(True)
    w.SetInputData(poly)
    w.SetDataModeToAscii()
    if w.Write() != 1:
        raise RuntimeError("Failed serializing VTP")
    return w.GetOutputString()


def _add_float_array(pd_data, name: str, arr: np.ndarray, set_active: bool = False) -> None:
    from vtk.util import numpy_support

    va = numpy_support.numpy_to_vtk(np.asarray(arr, dtype=np.float32), deep=True)
    va.SetName(name)
    pd_data.AddArray(va)
    if set_active:
        pd_data.SetActiveScalars(name)


def _carreau_yasuda_mu(gamma_dot: np.ndarray, rheology: str) -> np.ndarray:
    if rheology == "newtonian":
        return np.full_like(gamma_dot, NEWTONIAN_MU, dtype=np.float64)
    g = np.maximum(gamma_dot, 0.0)
    return CY_MU_INF + (CY_MU_0 - CY_MU_INF) * np.power(1.0 + np.power(CY_LAMBDA * g, CY_A), (CY_N - 1.0) / CY_A)


def _build_centerline_and_radius(p: BloodSimParams, n_s: int):
    D0 = p.diameter_mm * 1e-3
    R0 = 0.5 * D0
    sev = p.severity_pct / 100.0

    if p.geometry == "curved":
        L1 = 2.0 * D0
        Rb = 2.5 * D0
        L_arc = 0.5 * math.pi * Rb
        L2 = 2.1 * D0
        L_tot = L1 + L_arc + L2
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)

        s_c = L1 + 0.5 * L_arc
        w_s = 1.15 * D0
        for i, s in enumerate(s_vals):
            if s <= L1:
                centers[i] = [s, 0.0, 0.0]
                tangents[i] = [1.0, 0.0, 0.0]
                normals[i] = [0.0, 1.0, 0.0]
            elif s <= L1 + L_arc:
                th = (s - L1) / Rb
                centers[i] = [L1 + Rb * math.sin(th), Rb * (1.0 - math.cos(th)), 0.0]
                tangents[i] = [math.cos(th), math.sin(th), 0.0]
                normals[i] = [-math.sin(th), math.cos(th), 0.0]
            else:
                ds = s - (L1 + L_arc)
                centers[i] = [L1 + Rb, Rb + ds, 0.0]
                tangents[i] = [0.0, 1.0, 0.0]
                normals[i] = [-1.0, 0.0, 0.0]

            if sev > 0.0 and abs(s - s_c) <= w_s:
                bell = 0.5 * (1.0 + math.cos(math.pi * (s - s_c) / w_s))
                radii[i] = R0 * (1.0 - sev * bell)
    elif p.geometry == "aneurysm":
        L_tot = 8.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_c = 0.46 * L_tot
        w_a = 1.65 * D0
        for i, s in enumerate(s_vals):
            bell = 0.5 * (1.0 + math.cos(math.pi * (s - s_c) / w_a)) if abs(s - s_c) <= w_a else 0.0
            centers[i] = [s, 0.12 * sev * R0 * bell, 0.0]
            radii[i] = R0 * (1.0 + sev * bell)
    else:
        # Arterial plaque stenosis
        L_tot = 8.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_c = 0.40 * L_tot
        w_s = 1.15 * D0
        for i, s in enumerate(s_vals):
            bell = 0.5 * (1.0 + math.cos(math.pi * (s - s_c) / w_s)) if abs(s - s_c) <= w_s else 0.0
            centers[i] = [s, 0.14 * sev * R0 * bell, 0.0]
            radii[i] = R0 * (1.0 - sev * bell)

    return D0, R0, L_tot, s_vals, centers, tangents, normals, radii


def run_blood_sim_3d(raw_params: BloodSimParams) -> Dict[str, Any]:
    import vtk
    from vtk.util import numpy_support

    t_start = time.perf_counter()
    p = raw_params.normalized()
    case_key = p.case_key()

    # Boundary-layer-clustered structured-to-tetrahedral arterial FEM mesh (~34.3k tets)
    n_s = 53
    n_t = 20
    rho_rings = np.array([0.20, 0.42, 0.62, 0.79, 0.91, 1.00], dtype=np.float64)
    n_r = len(rho_rings)  # 6

    D0, R0, L_tot, s_vals, centers, tangents, normals, radii = _build_centerline_and_radius(p, n_s)
    binormal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    npc = 1 + n_r * n_t
    n_pts = n_s * npc
    pts = np.zeros((n_pts, 3), dtype=np.float64)

    thetas = np.linspace(0.0, 2.0 * math.pi, n_t, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for i_s in range(n_s):
        c = centers[i_s]
        nrm = normals[i_s]
        r_loc = radii[i_s]
        base = i_s * npc
        pts[base] = c
        for i_r in range(n_r):
            rr = r_loc * rho_rings[i_r]
            idx0 = base + 1 + i_r * n_t
            pts[idx0 : idx0 + n_t] = (
                c[None, :]
                + (rr * cos_t)[:, None] * nrm[None, :]
                + (rr * sin_t)[:, None] * binormal[None, :]
            )

    def nid(i_s: int, i_r: int, i_t: int) -> int:
        if i_r == 0:
            return i_s * npc
        return i_s * npc + 1 + (i_r - 1) * n_t + (i_t % n_t)

    tets: List[List[int]] = []
    inlet_tris: List[List[int]] = []
    inlet_eid: List[int] = []
    outlet_tris: List[List[int]] = []
    outlet_eid: List[int] = []
    wall_tris: List[List[int]] = []
    wall_eid: List[int] = []

    for i_s in range(n_s - 1):
        for i_t in range(n_t):
            A0 = nid(i_s, 0, 0)
            A1 = nid(i_s + 1, 0, 0)
            B0 = nid(i_s, 1, i_t)
            C0 = nid(i_s, 1, i_t + 1)
            B1 = nid(i_s + 1, 1, i_t)
            C1 = nid(i_s + 1, 1, i_t + 1)

            tets.append([A0, A1, B1, C1])
            eid_p1 = len(tets)
            tets.append([A0, B0, B1, C1])
            tets.append([A0, B0, C1, C0])
            eid_p3 = len(tets)

            if i_s == 0:
                inlet_tris.append([A0, C0, B0])
                inlet_eid.append(eid_p3)
            if i_s == n_s - 2:
                outlet_tris.append([A1, B1, C1])
                outlet_eid.append(eid_p1)

        for i_r in range(1, n_r):
            for i_t in range(n_t):
                v000 = nid(i_s, i_r, i_t)
                v100 = nid(i_s + 1, i_r, i_t)
                v010 = nid(i_s, i_r + 1, i_t)
                v110 = nid(i_s + 1, i_r + 1, i_t)
                v001 = nid(i_s, i_r, i_t + 1)
                v101 = nid(i_s + 1, i_r, i_t + 1)
                v011 = nid(i_s, i_r + 1, i_t + 1)
                v111 = nid(i_s + 1, i_r + 1, i_t + 1)

                tets.append([v000, v100, v110, v111])
                eid_h1 = len(tets)
                tets.append([v000, v100, v101, v111])
                eid_h2 = len(tets)
                tets.append([v000, v010, v110, v111])
                eid_h3 = len(tets)
                tets.append([v000, v010, v011, v111])
                eid_h4 = len(tets)
                tets.append([v000, v001, v101, v111])
                tets.append([v000, v001, v011, v111])
                eid_h6 = len(tets)

                if i_s == 0:
                    inlet_tris.append([v000, v011, v010])
                    inlet_eid.append(eid_h4)
                    inlet_tris.append([v000, v001, v011])
                    inlet_eid.append(eid_h6)
                if i_s == n_s - 2:
                    outlet_tris.append([v100, v110, v111])
                    outlet_eid.append(eid_h1)
                    outlet_tris.append([v100, v111, v101])
                    outlet_eid.append(eid_h2)
                if i_r == n_r - 1:
                    wall_tris.append([v010, v110, v111])
                    wall_eid.append(eid_h3)
                    wall_tris.append([v010, v111, v011])
                    wall_eid.append(eid_h4)

    tets_np = np.asarray(tets, dtype=np.int64)
    p0 = pts[tets_np[:, 0]]
    p1 = pts[tets_np[:, 1]]
    p2 = pts[tets_np[:, 2]]
    p3 = pts[tets_np[:, 3]]
    det = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)
    neg = det < 0
    if np.any(neg):
        tets_np[neg, 2], tets_np[neg, 3] = tets_np[neg, 3].copy(), tets_np[neg, 2].copy()

    n_el = int(len(tets_np))
    workdir = Path(tempfile.mkdtemp(prefix="sv_blood_"))

    try:
        mesh_dir = workdir / "mesh"
        surf_dir = mesh_dir / "mesh-surfaces"
        surf_dir.mkdir(parents=True, exist_ok=True)

        ug = vtk.vtkUnstructuredGrid()
        vpts = vtk.vtkPoints()
        vpts.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
        ug.SetPoints(vpts)

        conn = np.hstack([np.full((n_el, 1), 4, dtype=np.int64), tets_np]).ravel()
        cells = vtk.vtkCellArray()
        cells.SetCells(n_el, numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
        ug.SetCells(vtk.VTK_TETRA, cells)

        gnid = numpy_support.numpy_to_vtk(np.arange(1, n_pts + 1, dtype=np.int32), deep=True)
        gnid.SetName("GlobalNodeID")
        ug.GetPointData().AddArray(gnid)

        geid = numpy_support.numpy_to_vtk(np.arange(1, n_el + 1, dtype=np.int32), deep=True)
        geid.SetName("GlobalElementID")
        ug.GetCellData().AddArray(geid)

        w_vtu = vtk.vtkXMLUnstructuredGridWriter()
        w_vtu.SetFileName(str(mesh_dir / "mesh-complete.mesh.vtu"))
        w_vtu.SetInputData(ug)
        if w_vtu.Write() != 1:
            raise RuntimeError("Failed writing mesh-complete.mesh.vtu")

        def write_face_vtp(fname: str, tris_list: List[List[int]], eids_list: List[int]) -> Tuple[np.ndarray, np.ndarray]:
            tris_arr = np.asarray(tris_list, dtype=np.int64)
            uniq_nodes, inv = np.unique(tris_arr.ravel(), return_inverse=True)
            local_tris = inv.reshape(-1, 3)
            f_pts = pts[uniq_nodes]

            pd = vtk.vtkPolyData()
            fp = vtk.vtkPoints()
            fp.SetData(numpy_support.numpy_to_vtk(f_pts, deep=True))
            pd.SetPoints(fp)

            nt = len(local_tris)
            tconn = np.hstack([np.full((nt, 1), 3, dtype=np.int64), local_tris]).ravel()
            ca = vtk.vtkCellArray()
            ca.SetCells(nt, numpy_support.numpy_to_vtkIdTypeArray(tconn, deep=True))
            pd.SetPolys(ca)

            f_gnid = numpy_support.numpy_to_vtk((uniq_nodes + 1).astype(np.int32), deep=True)
            f_gnid.SetName("GlobalNodeID")
            pd.GetPointData().AddArray(f_gnid)

            f_geid = numpy_support.numpy_to_vtk(np.asarray(eids_list, dtype=np.int32), deep=True)
            f_geid.SetName("GlobalElementID")
            pd.GetCellData().AddArray(f_geid)

            wv = vtk.vtkXMLPolyDataWriter()
            wv.SetFileName(str(surf_dir / fname))
            wv.SetInputData(pd)
            if wv.Write() != 1:
                raise RuntimeError(f"Failed writing {fname}")
            return uniq_nodes, local_tris

        write_face_vtp("inlet.vtp", inlet_tris, inlet_eid)
        write_face_vtp("outlet.vtp", outlet_tris, outlet_eid)
        wall_uniq_nodes, wall_local_tris = write_face_vtp("wall.vtp", wall_tris, wall_eid)

        # Flow physics & adaptive Courant-friendly time step
        Q_m3s = (p.flow_ml_min * 1e-6) / 60.0
        A0 = math.pi * R0 * R0
        U_in = Q_m3s / max(A0, 1e-12)
        r_min = float(np.min(radii))
        U_throat_est = Q_m3s / max(math.pi * r_min * r_min, 1e-12)
        dx_axial = L_tot / (n_s - 1)
        # Choose dt so convective transit through throat is well-resolved over 24 steps (~4-5 throat sweeps)
        t_transit = L_tot / max(U_throat_est, 0.08)
        dt = min(max(t_transit / 14.0, 2.0 * dx_axial / max(U_throat_est, 0.1)), 0.008)
        n_steps = 24
        t_end = n_steps * dt

        P_distal_pa = p.distal_bp_mmhg * MMHG_TO_PA
        R_out = P_distal_pa / max(Q_m3s, 1e-12)

        with open(workdir / "inflow.flow", "w", encoding="utf-8") as f:
            f.write("5 2\n")
            f.write(f"{0.00 * t_end:.6e} {-0.35 * Q_m3s:.8e}\n")
            f.write(f"{0.20 * t_end:.6e} {-0.78 * Q_m3s:.8e}\n")
            f.write(f"{0.42 * t_end:.6e} {-1.00 * Q_m3s:.8e}\n")
            f.write(f"{0.75 * t_end:.6e} {-1.00 * Q_m3s:.8e}\n")
            f.write(f"{1.25 * t_end:.6e} {-1.00 * Q_m3s:.8e}\n")

        if p.rheology == "newtonian":
            visc_xml = f"""    <Viscosity model="Constant">
      <Value>{NEWTONIAN_MU}</Value>
    </Viscosity>"""
        else:
            visc_xml = f"""    <Viscosity model="Carreau-Yasuda">
      <Limiting_high_shear_rate_viscosity>{CY_MU_INF}</Limiting_high_shear_rate_viscosity>
      <Limiting_low_shear_rate_viscosity>{CY_MU_0}</Limiting_low_shear_rate_viscosity>
      <Shear_rate_tensor_multiplier>{CY_LAMBDA}</Shear_rate_tensor_multiplier>
      <Shear_rate_tensor_exponent>{CY_A}</Shear_rate_tensor_exponent>
      <Power_law_index>{CY_N}</Power_law_index>
    </Viscosity>"""

        solver_xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<svMultiPhysicsFile version="1.0">
  <GeneralSimulationParameters>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_spatial_dimensions>3</Number_of_spatial_dimensions>
    <Number_of_time_steps>{n_steps}</Number_of_time_steps>
    <Time_step_size>{dt:.6e}</Time_step_size>
    <Spectral_radius_of_infinite_time_step>0.5</Spectral_radius_of_infinite_time_step>
    <Searched_file_name_to_trigger_stop>STOP_SIM</Searched_file_name_to_trigger_stop>
    <Save_results_to_VTK_format>true</Save_results_to_VTK_format>
    <Name_prefix_of_saved_VTK_files>result</Name_prefix_of_saved_VTK_files>
    <Increment_in_saving_VTK_files>{n_steps}</Increment_in_saving_VTK_files>
    <Start_saving_after_time_step>1</Start_saving_after_time_step>
    <Increment_in_saving_restart_files>{n_steps}</Increment_in_saving_restart_files>
    <Convert_BIN_to_VTK_format>false</Convert_BIN_to_VTK_format>
    <Verbose>true</Verbose>
    <Warning>false</Warning>
    <Debug>false</Debug>
  </GeneralSimulationParameters>

  <Add_mesh name="msh">
    <Mesh_file_path>mesh/mesh-complete.mesh.vtu</Mesh_file_path>
    <Add_face name="inlet">
      <Face_file_path>mesh/mesh-surfaces/inlet.vtp</Face_file_path>
    </Add_face>
    <Add_face name="outlet">
      <Face_file_path>mesh/mesh-surfaces/outlet.vtp</Face_file_path>
    </Add_face>
    <Add_face name="wall">
      <Face_file_path>mesh/mesh-surfaces/wall.vtp</Face_file_path>
    </Add_face>
  </Add_mesh>

  <Add_equation type="fluid">
    <Coupled>true</Coupled>
    <Min_iterations>1</Min_iterations>
    <Max_iterations>4</Max_iterations>
    <Tolerance>1e-3</Tolerance>
    <Backflow_stabilization_coefficient>0.25</Backflow_stabilization_coefficient>
    <Density>{BLOOD_RHO}</Density>
{visc_xml}

    <Output type="Spatial">
      <Velocity>true</Velocity>
      <Pressure>true</Pressure>
      <WSS>true</WSS>
    </Output>

    <LS type="NS">
      <Linear_algebra type="fsils">
        <Preconditioner>fsils</Preconditioner>
      </Linear_algebra>
      <Max_iterations>12</Max_iterations>
      <NS_GM_max_iterations>8</NS_GM_max_iterations>
      <NS_CG_max_iterations>250</NS_CG_max_iterations>
      <Tolerance>1e-3</Tolerance>
      <NS_GM_tolerance>1e-3</NS_GM_tolerance>
      <NS_CG_tolerance>1e-3</NS_CG_tolerance>
    </LS>

    <Add_BC name="inlet">
      <Type>Dir</Type>
      <Time_dependence>Unsteady</Time_dependence>
      <Temporal_values_file_path>inflow.flow</Temporal_values_file_path>
      <Profile>Parabolic</Profile>
      <Impose_flux>true</Impose_flux>
      <Zero_out_perimeter>true</Zero_out_perimeter>
    </Add_BC>

    <Add_BC name="outlet">
      <Type>Neu</Type>
      <Time_dependence>Resistance</Time_dependence>
      <Value>{R_out:.6f}</Value>
    </Add_BC>

    <Add_BC name="wall">
      <Type>Dir</Type>
      <Time_dependence>Steady</Time_dependence>
      <Value>0.0</Value>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
"""
        (workdir / "solver.xml").write_text(solver_xml, encoding="utf-8")
        t_mesh = time.perf_counter() - t_start

        mpiexec = _pick_exec(MPIEXEC_CANDIDATES)
        sv_bin = _pick_exec(SV_BIN_CANDIDATES)
        n_procs = min(12, os.cpu_count() or 8)

        env = os.environ.copy()
        env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"

        t_sv0 = time.perf_counter()
        proc = subprocess.run(
            [mpiexec, "-np", str(n_procs), sv_bin, "solver.xml"],
            cwd=str(workdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=280,
        )
        t_sv = time.perf_counter() - t_sv0

        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-35:])
            raise RuntimeError(f"SimVascular svMultiPhysics failed (rc={proc.returncode}):\n{tail}")

        res_candidates = sorted(workdir.rglob(f"result_{n_steps:03d}.vtu"))
        if not res_candidates:
            res_candidates = sorted(workdir.rglob("result_*.vtu"))
        if not res_candidates:
            raise RuntimeError("SimVascular finished without writing result_*.vtu")

        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(res_candidates[-1]))
        reader.Update()
        res_ug = reader.GetOutput()

        # Compute 3D velocity gradient tensor -> shear rate -> Carreau-Yasuda apparent viscosity
        grad_f = vtk.vtkGradientFilter()
        grad_f.SetInputData(res_ug)
        grad_f.SetInputScalars(vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "Velocity")
        grad_f.SetResultArrayName("VelGrad")
        grad_f.Update()
        res_grad_ug = grad_f.GetOutput()

        res_pd = res_grad_ug.GetPointData()
        vel_res = numpy_support.vtk_to_numpy(res_pd.GetArray("Velocity")).astype(np.float64)
        pres_res = numpy_support.vtk_to_numpy(res_pd.GetArray("Pressure")).astype(np.float64)
        wss_res = numpy_support.vtk_to_numpy(res_pd.GetArray("WSS")).astype(np.float64)
        vgrad_res = numpy_support.vtk_to_numpy(res_pd.GetArray("VelGrad")).astype(np.float64).reshape(-1, 3, 3)

        D_sym = 0.5 * (vgrad_res + np.swapaxes(vgrad_res, 1, 2))
        gamma_dot_res = np.sqrt(2.0 * np.sum(D_sym * D_sym, axis=(1, 2)))
        mu_pas_res = _carreau_yasuda_mu(gamma_dot_res, p.rheology)
        mu_mpas_res = mu_pas_res * 1000.0
        u_mag_res = np.linalg.norm(vel_res, axis=1)
        p_mmhg_res = pres_res / MMHG_TO_PA
        wss_sv_res = np.linalg.norm(wss_res, axis=1)
        tau_visc_res = np.maximum(wss_sv_res, mu_pas_res * gamma_dot_res)

        # Attach rich scalar fields to res_grad_ug for VTK cutting & streamline tracing
        _add_float_array(res_pd, "U_mag", u_mag_res, set_active=True)
        _add_float_array(res_pd, "p_mmhg", p_mmhg_res)
        _add_float_array(res_pd, "mu_mpas", mu_mpas_res)
        _add_float_array(res_pd, "WSS_pa", tau_visc_res)

        # Map MPI-partitioned result nodes back onto our structured (i_s, i_r, i_t) vertex indices
        locator = vtk.vtkStaticPointLocator()
        locator.SetDataSet(res_grad_ug)
        locator.BuildLocator()
        orig_to_res = np.array([locator.FindClosestPoint(pts[i]) for i in range(n_pts)], dtype=np.int64)

        u_mag_orig = u_mag_res[orig_to_res]
        u_vec_orig = vel_res[orig_to_res]
        p_pa_orig = pres_res[orig_to_res]
        p_mmhg_orig = p_mmhg_res[orig_to_res]
        wss_orig = wss_sv_res[orig_to_res]
        mu_mpas_orig = mu_mpas_res[orig_to_res]

        # 1) Build 3D Arterial Wall VTP (`wall.vtp`) with genuine SimVascular WSS + near-wall U_mag
        # For each wall node (i_r = n_r), find its near-wall sub-endothelial node (i_r = n_r - 1) so U_mag is non-zero
        near_wall_u = np.zeros(len(wall_uniq_nodes), dtype=np.float64)
        for idx_w, g_idx in enumerate(wall_uniq_nodes):
            i_s = int(g_idx // npc)
            rem = int(g_idx % npc) - 1
            i_t = int(rem % n_t)
            nw_idx = nid(i_s, n_r - 1, i_t)
            near_wall_u[idx_w] = u_mag_orig[nw_idx]

        wall_pd = vtk.vtkPolyData()
        w_vpts = vtk.vtkPoints()
        w_vpts.SetData(numpy_support.numpy_to_vtk(pts[wall_uniq_nodes].astype(np.float32), deep=True))
        wall_pd.SetPoints(w_vpts)
        nt_w = len(wall_local_tris)
        w_conn = np.hstack([np.full((nt_w, 1), 3, dtype=np.int64), wall_local_tris]).ravel()
        w_ca = vtk.vtkCellArray()
        w_ca.SetCells(nt_w, numpy_support.numpy_to_vtkIdTypeArray(w_conn, deep=True))
        wall_pd.SetPolys(w_ca)

        w_pdata = wall_pd.GetPointData()
        _add_float_array(w_pdata, "WSS_pa", wss_orig[wall_uniq_nodes], set_active=True)
        _add_float_array(w_pdata, "U_mag", near_wall_u)
        _add_float_array(w_pdata, "p_mmhg", p_mmhg_orig[wall_uniq_nodes])
        _add_float_array(w_pdata, "mu_mpas", mu_mpas_orig[wall_uniq_nodes])

        norm_f = vtk.vtkPolyDataNormals()
        norm_f.SetInputData(wall_pd)
        norm_f.ComputePointNormalsOn()
        norm_f.SplittingOff()
        norm_f.Update()
        wall_vtp_str = _poly_to_ascii(norm_f.GetOutput())

        # 2) Build Longitudinal Symmetry Slice VTP (`slice_long.vtp`) at z = 0
        plane_z = vtk.vtkPlane()
        plane_z.SetOrigin(0.0, 0.0, 0.0)
        plane_z.SetNormal(0.0, 0.0, 1.0)
        cutter = vtk.vtkCutter()
        cutter.SetInputData(res_grad_ug)
        cutter.SetCutFunction(plane_z)
        cutter.Update()
        tri_f = vtk.vtkTriangleFilter()
        tri_f.SetInputData(cutter.GetOutput())
        tri_f.Update()
        long_pd = tri_f.GetOutput()
        # Keep only our 4 compact display arrays
        l_pdata = long_pd.GetPointData()
        keep_names = {"WSS_pa", "U_mag", "p_mmhg", "mu_mpas"}
        for arr_name in [l_pdata.GetArrayName(i) for i in range(l_pdata.GetNumberOfArrays())]:
            if arr_name not in keep_names:
                l_pdata.RemoveArray(arr_name)
        l_pdata.SetActiveScalars("U_mag")
        slice_long_str = _poly_to_ascii(long_pd)

        # 3) Build 5 Axial Cross-Section Lumen Disks (`slice_cross.vtp`) directly from structured stations
        station_fracs = [0.12, 0.28, 0.44, 0.64, 0.86]
        station_ids = sorted({min(max(int(round(f * (n_s - 1))), 1), n_s - 2) for f in station_fracs})
        cross_pts_list = []
        cross_tris_list = []
        cross_idx_list = []
        pt_offset = 0
        for i_s in station_ids:
            st_nodes = np.arange(i_s * npc, (i_s + 1) * npc, dtype=np.int64)
            cross_pts_list.append(pts[st_nodes])
            cross_idx_list.append(st_nodes)
            # Inner fan (center=0 to ring 1: 1..n_t)
            for i_t in range(n_t):
                b = 1 + i_t
                c = 1 + ((i_t + 1) % n_t)
                cross_tris_list.append([pt_offset + 0, pt_offset + b, pt_offset + c])
            # Annular rings
            for i_r in range(1, n_r):
                for i_t in range(n_t):
                    t_next = (i_t + 1) % n_t
                    r0_a = 1 + (i_r - 1) * n_t + i_t
                    r0_b = 1 + (i_r - 1) * n_t + t_next
                    r1_a = 1 + i_r * n_t + i_t
                    r1_b = 1 + i_r * n_t + t_next
                    cross_tris_list.append([pt_offset + r0_a, pt_offset + r1_a, pt_offset + r1_b])
                    cross_tris_list.append([pt_offset + r0_a, pt_offset + r1_b, pt_offset + r0_b])
            pt_offset += npc

        cross_all_nodes = np.concatenate(cross_idx_list)
        cross_pd = vtk.vtkPolyData()
        c_vpts = vtk.vtkPoints()
        c_vpts.SetData(numpy_support.numpy_to_vtk(np.vstack(cross_pts_list).astype(np.float32), deep=True))
        cross_pd.SetPoints(c_vpts)
        nt_c = len(cross_tris_list)
        c_conn = np.hstack([np.full((nt_c, 1), 3, dtype=np.int64), np.asarray(cross_tris_list, dtype=np.int64)]).ravel()
        c_ca = vtk.vtkCellArray()
        c_ca.SetCells(nt_c, numpy_support.numpy_to_vtkIdTypeArray(c_conn, deep=True))
        cross_pd.SetPolys(c_ca)
        c_pdata = cross_pd.GetPointData()
        _add_float_array(c_pdata, "U_mag", u_mag_orig[cross_all_nodes], set_active=True)
        _add_float_array(c_pdata, "WSS_pa", tau_visc_res[orig_to_res[cross_all_nodes]])
        _add_float_array(c_pdata, "p_mmhg", p_mmhg_orig[cross_all_nodes])
        _add_float_array(c_pdata, "mu_mpas", mu_mpas_orig[cross_all_nodes])
        slice_cross_str = _poly_to_ascii(cross_pd)

        # 4) Build 3D Blood Streamlines (`streamlines.vtp`) seeded at proximal lumen + post-lesion zone
        res_pd.SetActiveVectors("Velocity")
        seeds = vtk.vtkPoints()
        c_seed = centers[1]
        n_seed = normals[1]
        r_seed = radii[1]
        seeds.InsertNextPoint(c_seed.tolist())
        for rf, cnt in [(0.34, 6), (0.68, 12)]:
            for k in range(cnt):
                ang = 2.0 * math.pi * k / cnt
                sp = c_seed + (r_seed * rf * math.cos(ang)) * n_seed + (r_seed * rf * math.sin(ang)) * binormal
                seeds.InsertNextPoint(sp.tolist())
        # Extra seeds in aneurysm sac or post-stenotic recirculation zone to capture vortices
        i_vort = int(round(0.46 * (n_s - 1))) if p.geometry == "aneurysm" else int(round(0.56 * (n_s - 1)))
        for k in range(6):
            ang = 2.0 * math.pi * k / 6.0
            sp = centers[i_vort] + (0.78 * radii[i_vort] * math.cos(ang)) * normals[i_vort] + (0.78 * radii[i_vort] * math.sin(ang)) * binormal
            seeds.InsertNextPoint(sp.tolist())

        seed_pd = vtk.vtkPolyData()
        seed_pd.SetPoints(seeds)

        rk = vtk.vtkRungeKutta45()
        streamer = vtk.vtkStreamTracer()
        streamer.SetInputData(res_grad_ug)
        streamer.SetSourceData(seed_pd)
        streamer.SetIntegrator(rk)
        streamer.SetIntegrationDirectionToBoth()
        streamer.SetMaximumPropagation(L_tot * 1.45)
        streamer.SetInitialIntegrationStep(0.25)
        streamer.SetMaximumNumberOfSteps(1200)
        streamer.SetTerminalSpeed(1e-5)
        streamer.Update()

        clean_st = streamer.GetOutput()
        st_pdata = clean_st.GetPointData()
        for arr_name in [st_pdata.GetArrayName(i) for i in range(st_pdata.GetNumberOfArrays())]:
            if arr_name not in {"U_mag", "p_mmhg"}:
                st_pdata.RemoveArray(arr_name)
        st_pdata.SetActiveScalars("U_mag")
        streamlines_str = _poly_to_ascii(clean_st)

        # 5) Quantitative Clinical KPIs & Charts
        # Exclude inlet/outlet rim nodes (i_s = 0, n_s - 1) from wall WSS extremes to avoid Dirichlet corner artifacts
        interior_wall_mask = np.array([(1 <= (idx // npc) <= n_s - 2) for idx in wall_uniq_nodes], dtype=bool)
        wall_wss_interior = wss_orig[wall_uniq_nodes][interior_wall_mask]

        s_over_d = [round(float(s / D0), 2) for s in s_vals]
        p_center_mmhg = [round(float(p_mmhg_orig[i_s * npc]), 2) for i_s in range(n_s)]
        wss_axial_pa = []
        for i_s in range(n_s):
            ring_nodes = [nid(i_s, n_r, it) for it in range(n_t)]
            wss_axial_pa.append(round(float(np.mean(wss_orig[ring_nodes])), 2))
        # Clamp first/last station WSS to neighbor for clean visual curve
        if len(wss_axial_pa) > 3:
            wss_axial_pa[0] = wss_axial_pa[1]
            wss_axial_pa[-1] = wss_axial_pa[-2]

        # Radial profile at developed downstream station (i_s = n_s - 5) along normal axis (it=0 vs it=n_t//2)
        i_prof = n_s - 5
        t_prof = tangents[i_prof]
        r_coords = []
        u_axial_vals = []
        mu_prof_vals = []
        for i_r in range(n_r, 0, -1):
            idx = nid(i_prof, i_r, n_t // 2)
            r_coords.append(-float(rho_rings[i_r - 1]))
            u_axial_vals.append(max(0.0, float(np.dot(u_vec_orig[idx], t_prof))))
            mu_prof_vals.append(float(mu_mpas_orig[idx]))
        idx_c = nid(i_prof, 0, 0)
        r_coords.append(0.0)
        u_axial_vals.append(max(0.0, float(np.dot(u_vec_orig[idx_c], t_prof))))
        mu_prof_vals.append(float(mu_mpas_orig[idx_c]))
        for i_r in range(1, n_r + 1):
            idx = nid(i_prof, i_r, 0)
            r_coords.append(float(rho_rings[i_r - 1]))
            u_axial_vals.append(max(0.0, float(np.dot(u_vec_orig[idx], t_prof))))
            mu_prof_vals.append(float(mu_mpas_orig[idx]))

        u_prof_max = max(max(u_axial_vals), 1e-6)
        u_norm_sv = [round(v / u_prof_max, 4) for v in u_axial_vals]
        u_poiseuille = [round(max(0.0, 1.0 - r * r), 4) for r in r_coords]

        p_prox_pa = float(np.mean([p_pa_orig[nid(1, ir, it)] for ir in range(1, n_r) for it in range(n_t)]))
        p_dist_pa = float(np.mean([p_pa_orig[nid(n_s - 2, ir, it)] for ir in range(1, n_r) for it in range(n_t)]))
        dp_pa = max(p_prox_pa - p_dist_pa, 0.0)
        p_prox_mmhg = p_prox_pa / MMHG_TO_PA
        p_dist_mmhg = p_dist_pa / MMHG_TO_PA
        dp_mmhg = dp_pa / MMHG_TO_PA
        ffr = p_dist_mmhg / max(p_prox_mmhg, 1e-3)

        mu_ref = NEWTONIAN_MU if p.rheology == "newtonian" else CY_MU_INF
        re_inlet = (BLOOD_RHO * U_in * D0) / mu_ref

        t_total = time.perf_counter() - t_start

        metrics = {
            "case_key": case_key,
            "solver": "SimVascular svMultiPhysics 1.0 (PETSc MPI FEM)",
            "params": asdict(p),
            "kpis": {
                "reynolds": int(round(re_inlet)),
                "inlet_velocity_ms": round(U_in, 3),
                "peak_velocity_ms": round(float(np.percentile(u_mag_orig, 99.8)), 3),
                "proximal_bp_mmhg": round(p_prox_mmhg, 1),
                "distal_bp_mmhg": round(p_dist_mmhg, 1),
                "pressure_drop_mmhg": round(dp_mmhg, 2),
                "pressure_drop_pa": round(dp_pa, 1),
                "ffr_index": round(min(max(ffr, 0.05), 1.0), 3),
                "mean_wss_pa": round(float(np.mean(wall_wss_interior)), 2),
                "max_wss_pa": round(float(np.percentile(wall_wss_interior, 99.5)), 2),
                "min_wss_pa": round(float(np.percentile(wall_wss_interior, 2.0)), 2),
                "mean_viscosity_mpas": round(float(np.mean(mu_mpas_orig)), 2),
                "n_elements": n_el,
                "n_nodes": n_pts,
                "vessel_length_mm": round(L_tot * 1000.0, 1),
                "diameter_m": round(D0, 5),
                "length_m": round(L_tot, 5),
            },
            "charts": {
                "axial_hemodynamics": {
                    "s_over_d": s_over_d,
                    "p_mmhg": p_center_mmhg,
                    "wss_pa": wss_axial_pa,
                },
                "radial_profile": {
                    "r_over_r": [round(r, 3) for r in r_coords],
                    "u_norm_sv": u_norm_sv,
                    "u_poiseuille": u_poiseuille,
                    "mu_mpas": [round(m, 2) for m in mu_prof_vals],
                },
            },
            "timing_sec": {
                "mesh_gen": round(t_mesh, 2),
                "simvascular_fem": round(t_sv, 2),
                "total": round(t_total, 2),
            },
            "computed_at": datetime.now(timezone.utc).isoformat(),
        }

        return {
            "metrics": metrics,
            "files_content": {
                "wall.vtp": wall_vtp_str,
                "slice_long.vtp": slice_long_str,
                "slice_cross.vtp": slice_cross_str,
                "streamlines.vtp": streamlines_str,
            },
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
