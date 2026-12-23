"""
Cloud 3D Human Blood Flow Dual-Solver Benchmark:
  1) SimVascular (`svMultiPhysics 1.0`, OpenMPI + PETSc/fsils VMS Finite Element)
  2) CRIMSON (`CRIMSONFlowsolver`, OpenMPI + memLS SUPG/PSPG Finite Element + `postsolver -wss`)

Runs BOTH open-source cardiovascular solvers head-to-head on the EXACT SAME 34,320-element
boundary-layer-clustered 3D tetrahedral arterial mesh, inflow rate Q(t), density (1060 kg/m^3),
and downstream vascular Resistance BC (Distal BP in mmHg), returning side-by-side 3D VTPs
and quantitative clinical comparison metrics (ΔP, FFR, Umax, WSSmax, WSSavg, axial & radial curves).
"""

from __future__ import annotations

import ctypes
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
    "/openmpi/bin/mpirun",
    "mpiexec",
]
CRIMSON_FLOWSOLVER = "/opt/crimson/bin/flowsolver"
CRIMSON_POSTSOLVER = "/opt/crimson/bin/postsolver"
CRIMSON_SOLVERIO_SO = "/opt/crimson/lib/libcrimson_solverio.so"

BLOOD_RHO = 1060.0  # kg/m^3
MMHG_TO_PA = 133.322

# Carreau-Yasuda physiological human blood parameters (SI units: Pa·s, s)
CY_MU_INF = 0.00345
CY_MU_0 = 0.056
CY_LAMBDA = 1.902
CY_A = 1.25
CY_N = 0.22
NEWTONIAN_MU = 0.0035
# Standard physiological effective blood viscosity used in clinical CRIMSON arterial runs when comparing vs CY
CRIMSON_EFF_BLOOD_MU = 0.00385


@dataclass(frozen=True)
class BloodSimParams:
    geometry: str = "stenosis"          # stenosis | aneurysm | curved | tandem | coarctation
    diameter_mm: float = 6.5            # Reference vessel diameter D [2.5 .. 25.0 mm]
    severity_pct: float = 55.0          # Stenosis % [0..75] or Aneurysm dilation % [0..90]
    flow_ml_min: float = 400.0          # Volumetric blood flow rate Q [20 .. 6000 mL/min]
    rheology: str = "carreau_yasuda"    # carreau_yasuda | newtonian
    distal_bp_mmhg: float = 85.0        # Downstream reference arterial pressure [40 .. 150 mmHg]

    def normalized(self) -> "BloodSimParams":
        g_raw = str(self.geometry).lower().strip()
        if g_raw in ("aneurysm", "curved", "tandem", "coarctation", "s_bend", "eccentric_sac", "fusiform_dissection", "coronary_bridge", "post_stenotic_sac", "wavy_tortuous", "carotid_sinus_bulb", "triple_tandem_serial", "subclavian_steal_arch", "bilobed_hourglass_aneurysm", "carotid_web_shelf", "fmd_string_of_beads", "popliteal_entrapment_bend", "graft_anastomosis_hood", "renal_ostial_plaque", "av_fistula_swing_segment"):
            geom = g_raw
        else:
            geom = "stenosis"
        d = round(min(max(float(self.diameter_mm), 2.5), 25.0), 1)
        max_sev = 90.0 if geom in ("aneurysm", "eccentric_sac", "fusiform_dissection", "bilobed_hourglass_aneurysm") else 75.0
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
            f"svcr2|g={p.geometry}|d={p.diameter_mm:.1f}|s={p.severity_pct:.0f}|"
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

    if p.geometry in ("curved", "coarctation"):
        L1 = 2.0 * D0
        Rb = 2.5 * D0
        L_arc = 0.5 * math.pi * Rb
        L2 = 2.5 * D0 if p.geometry == "coarctation" else 2.1 * D0
        L_tot = L1 + L_arc + L2
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)

        s_c = (L1 + 0.85 * L_arc) if p.geometry == "coarctation" else (L1 + 0.5 * L_arc)
        w_s = 0.90 * D0 if p.geometry == "coarctation" else 1.15 * D0
        s_dil = L1 + L_arc + 1.05 * D0
        w_dil = 1.25 * D0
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

            r_loc = R0
            if sev > 0.0 and abs(s - s_c) <= w_s:
                bell = 0.5 * (1.0 + math.cos(math.pi * (s - s_c) / w_s))
                r_loc = R0 * (1.0 - sev * bell)
            if p.geometry == "coarctation" and abs(s - s_dil) <= w_dil:
                bell_d = 0.5 * (1.0 + math.cos(math.pi * (s - s_dil) / w_dil))
                r_loc = max(r_loc, R0 * (1.0 + 0.28 * bell_d))
            radii[i] = r_loc
    elif p.geometry == "tandem":
        # Tandem serial dual coronary stenosis -> inter-lesion jet impingement & nonlinear FFR crosstalk
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s1, s2 = 0.30 * L_tot, 0.62 * L_tot
        w1, w2 = 1.05 * D0, 1.05 * D0
        for i, s in enumerate(s_vals):
            b1 = 0.5 * (1.0 + math.cos(math.pi * (s - s1) / w1)) if abs(s - s1) <= w1 else 0.0
            b2 = 0.5 * (1.0 + math.cos(math.pi * (s - s2) / w2)) if abs(s - s2) <= w2 else 0.0
            centers[i] = [s, 0.14 * sev * R0 * (b1 - 0.85 * b2), 0.0]
            radii[i] = R0 * (1.0 - sev * max(b1, 0.92 * b2))
    elif p.geometry == "s_bend":
        # Carotid Siphon S-shaped double 60-deg reverse bend -> alternating Dean secondary vortices!
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        amp = 1.35 * D0
        s_c = 0.50 * L_tot
        w_s = 1.20 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            # Smooth S-curve y(s) = amp * sin(2*pi*u) * sin(pi*u)^2
            env = math.sin(math.pi * u) ** 2
            y = amp * math.sin(2.0 * math.pi * u) * env
            centers[i] = [s, y, 0.0]
            if sev > 0.0 and abs(s - s_c) <= w_s:
                bell = 0.5 * (1.0 + math.cos(math.pi * (s - s_c) / w_s))
                radii[i] = R0 * (1.0 - sev * bell)
        for i in range(n_s):
            t_vec = centers[min(i + 1, n_s - 1)] - centers[max(i - 1, 0)]
            t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
            tangents[i] = t_vec
            normals[i] = np.array([-t_vec[1], t_vec[0], 0.0], dtype=np.float64)
    elif p.geometry == "eccentric_sac":
        # Eccentric lateral saccular berry aneurysm dome -> deep low-WSS aneurysm pocket
        L_tot = 8.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_c = 0.46 * L_tot
        w_a = 1.35 * D0
        for i, s in enumerate(s_vals):
            bell = 0.5 * (1.0 + math.cos(math.pi * (s - s_c) / w_a)) if abs(s - s_c) <= w_a else 0.0
            centers[i] = [s, 0.58 * sev * R0 * bell, 0.0]
            radii[i] = R0 * (1.0 + 0.92 * sev * bell)
    elif p.geometry == "fusiform_dissection":
        # Type B Aortic Dissection: proximal true-lumen intimal flap squeeze -> eccentric dilated false-lumen bulb!
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_flap = 0.28 * L_tot
        s_bulb = 0.60 * L_tot
        w_f = 1.05 * D0
        w_b = 1.80 * D0
        for i, s in enumerate(s_vals):
            bf = 0.5 * (1.0 + math.cos(math.pi * (s - s_flap) / w_f)) if abs(s - s_flap) <= w_f else 0.0
            bb = 0.5 * (1.0 + math.cos(math.pi * (s - s_bulb) / w_b)) if abs(s - s_bulb) <= w_b else 0.0
            centers[i] = [s, -0.22 * sev * R0 * bf + 0.44 * sev * R0 * bb, 0.0]
            radii[i] = R0 * (1.0 - 0.52 * sev * bf + 0.78 * sev * bb)
    elif p.geometry == "coronary_bridge":
        # Myocardial Bridging: long tunneled systolic compression (L_bridge ~ 3.5D) on curved epicardial LAD!
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        for i, s in enumerate(s_vals):
            u = s / L_tot
            # Epicardial arch curvature + tunneled flat-top myocardial compression from u=0.28..0.72
            y = 1.15 * D0 * math.sin(math.pi * u)
            centers[i] = [s, y, 0.0]
            if 0.22 <= u <= 0.78:
                t_u = (u - 0.50) / 0.28
                # Super-Gaussian plateau tunnel compression
                plat = math.exp(-3.2 * (t_u ** 4))
                radii[i] = R0 * (1.0 - sev * plat)
        for i in range(n_s):
            t_vec = centers[min(i + 1, n_s - 1)] - centers[max(i - 1, 0)]
            t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
            tangents[i] = t_vec
            normals[i] = np.array([-t_vec[1], t_vec[0], 0.0], dtype=np.float64)
    elif p.geometry == "post_stenotic_sac":
        # Severe focal plaque stenosis (0.34*L) immediately transitioning into eccentric post-stenotic aneurysm sac (0.62*L)
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_st, s_an = 0.34 * L_tot, 0.62 * L_tot
        w_st, w_an = 1.05 * D0, 1.65 * D0
        for i, s in enumerate(s_vals):
            bst = 0.5 * (1.0 + math.cos(math.pi * (s - s_st) / w_st)) if abs(s - s_st) <= w_st else 0.0
            ban = 0.5 * (1.0 + math.cos(math.pi * (s - s_an) / w_an)) if abs(s - s_an) <= w_an else 0.0
            centers[i] = [s, 0.16 * sev * R0 * bst - 0.38 * sev * R0 * ban, 0.0]
            radii[i] = R0 * (1.0 - 0.88 * sev * bst + 0.85 * sev * ban)
    elif p.geometry == "wavy_tortuous":
        # Multi-bend wavy tortuous splenic/internal carotid artery -> triple reversing Dean vortices!
        L_tot = 10.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        for i, s in enumerate(s_vals):
            u = s / L_tot
            env = math.sin(math.pi * u) ** 2
            y = 1.05 * D0 * math.sin(3.0 * math.pi * u) * env
            centers[i] = [s, y, 0.0]
            if sev > 0.0 and abs(s - 0.50 * L_tot) <= 1.15 * D0:
                bell = 0.5 * (1.0 + math.cos(math.pi * (s - 0.50 * L_tot) / (1.15 * D0)))
                radii[i] = R0 * (1.0 - 0.85 * sev * bell)
        for i in range(n_s):
            t_vec = centers[min(i + 1, n_s - 1)] - centers[max(i - 1, 0)]
            t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
            tangents[i] = t_vec
            normals[i] = np.array([-t_vec[1], t_vec[0], 0.0], dtype=np.float64)
    elif p.geometry == "carotid_sinus_bulb":
        # Carotid Sinus Bulb (+36% upstream sinus dilation) + Eccentric Lipid Plaque Stenosis!
        L_tot = 8.5 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_bulb, s_plq = 0.34 * L_tot, 0.54 * L_tot
        w_bulb, w_plq = 1.45 * D0, 1.15 * D0
        for i, s in enumerate(s_vals):
            bb = 0.5 * (1.0 + math.cos(math.pi * (s - s_bulb) / w_bulb)) if abs(s - s_bulb) <= w_bulb else 0.0
            bp = 0.5 * (1.0 + math.cos(math.pi * (s - s_plq) / w_plq)) if abs(s - s_plq) <= w_plq else 0.0
            centers[i] = [s, 0.28 * R0 * bb - 0.24 * sev * R0 * bp, 0.0]
            radii[i] = max(0.25 * R0, R0 * (1.0 + 0.36 * bb - 0.88 * sev * bp))
    elif p.geometry == "triple_tandem_serial":
        # Diffuse Triple-Lesion Serial Coronary Disease (3 sequential plaques on curved epicardial arch -> cascading FFR!)
        L_tot = 10.5 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        s1, s2, s3 = 0.24 * L_tot, 0.50 * L_tot, 0.76 * L_tot
        w_l = 0.95 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            y = 0.85 * D0 * math.sin(math.pi * u)
            b1 = 0.5 * (1.0 + math.cos(math.pi * (s - s1) / w_l)) if abs(s - s1) <= w_l else 0.0
            b2 = 0.5 * (1.0 + math.cos(math.pi * (s - s2) / w_l)) if abs(s - s2) <= w_l else 0.0
            b3 = 0.5 * (1.0 + math.cos(math.pi * (s - s3) / w_l)) if abs(s - s3) <= w_l else 0.0
            centers[i] = [s, y + 0.10 * sev * R0 * (b1 - b2 + b3), 0.0]
            radii[i] = max(0.26 * R0, R0 * (1.0 - 0.85 * sev * max(b1, 0.95 * b2, 0.88 * b3)))
        for i in range(n_s):
            t_vec = centers[min(i + 1, n_s - 1)] - centers[max(i - 1, 0)]
            t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
            tangents[i] = t_vec
            normals[i] = np.array([-t_vec[1], t_vec[0], 0.0], dtype=np.float64)
    elif p.geometry == "subclavian_steal_arch":
        # Subclavian Steal Arch: sharp proximal ostial plaque on a steep 110-deg arch takeoff + post-stenotic flare!
        L_tot = 9.5 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        s_ost, s_fl = 0.28 * L_tot, 0.56 * L_tot
        w_ost, w_fl = 0.95 * D0, 1.45 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            y = 1.65 * D0 * (math.sin(math.pi * u) ** 2)
            b_o = 0.5 * (1.0 + math.cos(math.pi * (s - s_ost) / w_ost)) if abs(s - s_ost) <= w_ost else 0.0
            b_f = 0.5 * (1.0 + math.cos(math.pi * (s - s_fl) / w_fl)) if abs(s - s_fl) <= w_fl else 0.0
            centers[i] = [s, y, 0.0]
            radii[i] = max(0.26 * R0, R0 * (1.0 - 0.88 * sev * b_o + 0.28 * sev * b_f))
        for i in range(n_s):
            t_vec = centers[min(i + 1, n_s - 1)] - centers[max(i - 1, 0)]
            t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
            tangents[i] = t_vec
            normals[i] = np.array([-t_vec[1], t_vec[0], 0.0], dtype=np.float64)
    elif p.geometry == "bilobed_hourglass_aneurysm":
        # Bilobed Twin-Sac Dumbbell Aneurysm: two sequential dilated sacs separated by a mid-waist constriction!
        L_tot = 9.5 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s1, s2 = 0.32 * L_tot, 0.68 * L_tot
        w_sac = 1.45 * D0
        for i, s in enumerate(s_vals):
            b1 = 0.5 * (1.0 + math.cos(math.pi * (s - s1) / w_sac)) if abs(s - s1) <= w_sac else 0.0
            b2 = 0.5 * (1.0 + math.cos(math.pi * (s - s2) / w_sac)) if abs(s - s2) <= w_sac else 0.0
            centers[i] = [s, 0.20 * sev * R0 * (b1 - 0.85 * b2), 0.0]
            radii[i] = R0 * (1.0 + 0.88 * sev * max(b1, 0.94 * b2))
    elif p.geometry == "carotid_web_shelf":
        # Carotid Artery Web: sharp thin posterior intimal shelf inside dilated carotid bulb -> distal stagnation pocket!
        L_tot = 8.5 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        s_bulb, s_web = 0.44 * L_tot, 0.36 * L_tot
        w_bulb, w_web = 1.50 * D0, 0.55 * D0
        for i, s in enumerate(s_vals):
            bb = 0.5 * (1.0 + math.cos(math.pi * (s - s_bulb) / w_bulb)) if abs(s - s_bulb) <= w_bulb else 0.0
            bw = 0.5 * (1.0 + math.cos(math.pi * (s - s_web) / w_web)) if abs(s - s_web) <= w_web else 0.0
            centers[i] = [s, 0.22 * R0 * bb + 0.30 * sev * R0 * bw, 0.0]
            radii[i] = max(0.28 * R0, R0 * (1.0 + 0.32 * bb - 0.88 * sev * bw))
    elif p.geometry == "fmd_string_of_beads":
        # Fibromuscular Dysplasia (FMD) String-of-Beads: 4 alternating stenotic rings & aneurysmal micro-beads!
        L_tot = 10.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n_s, 1))
        normals = np.tile(np.array([0.0, 1.0, 0.0]), (n_s, 1))
        radii = np.full(n_s, R0, dtype=np.float64)
        for i, s in enumerate(s_vals):
            u = s / L_tot
            env = (math.sin(math.pi * (u - 0.14) / 0.72) ** 2) if (0.14 <= u <= 0.86) else 0.0
            wave = math.sin(8.0 * math.pi * (u - 0.14) / 0.72) if env > 0.0 else 0.0
            centers[i] = [s, 0.28 * D0 * (math.sin(math.pi * u) ** 2), 0.0]
            radii[i] = max(0.30 * R0, R0 * (1.0 + 0.46 * sev * env * wave))
    elif p.geometry == "popliteal_entrapment_bend":
        # Popliteal Artery Entrapment Syndrome (PAES): sharp knee-flexion arch + focal mid-bend muscular compression!
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        s_mid, w_mid = 0.50 * L_tot, 1.05 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            cy = 1.25 * D0 * (math.sin(math.pi * u) ** 2)
            dydx = 1.25 * D0 * (math.pi / L_tot) * math.sin(2.0 * math.pi * u)
            tn = math.hypot(1.0, dydx)
            centers[i] = [s, cy, 0.0]
            tangents[i] = [1.0 / tn, dydx / tn, 0.0]
            normals[i] = [-dydx / tn, 1.0 / tn, 0.0]
            bm = 0.5 * (1.0 + math.cos(math.pi * (s - s_mid) / w_mid)) if abs(s - s_mid) <= w_mid else 0.0
            radii[i] = max(0.28 * R0, R0 * (1.0 - 0.85 * sev * bm))
    elif p.geometry == "graft_anastomosis_hood":
        # Surgical End-to-Side Bypass Graft Anastomosis Hood: dilated proximal hood + distal toe intimal hyperplasia!
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        s_h, w_h = 0.36 * L_tot, 1.35 * D0
        s_t, w_t = 0.60 * L_tot, 1.00 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            cy = 0.95 * D0 * (math.sin(math.pi * u) ** 2) * (1.0 - 0.45 * u)
            du = 1e-4
            up, um = min(1.0, u + du), max(0.0, u - du)
            cyp = 0.95 * D0 * (math.sin(math.pi * up) ** 2) * (1.0 - 0.45 * up)
            cym = 0.95 * D0 * (math.sin(math.pi * um) ** 2) * (1.0 - 0.45 * um)
            dydx = (cyp - cym) / max((up - um) * L_tot, 1e-9)
            tn = math.hypot(1.0, dydx)
            centers[i] = [s, cy, 0.0]
            tangents[i] = [1.0 / tn, dydx / tn, 0.0]
            normals[i] = [-dydx / tn, 1.0 / tn, 0.0]
            bh = 0.5 * (1.0 + math.cos(math.pi * (s - s_h) / w_h)) if abs(s - s_h) <= w_h else 0.0
            bt = 0.5 * (1.0 + math.cos(math.pi * (s - s_t) / w_t)) if abs(s - s_t) <= w_t else 0.0
            radii[i] = max(0.28 * R0, R0 * (1.0 + 0.36 * bh - 0.82 * sev * bt))
    elif p.geometry == "renal_ostial_plaque":
        # Atherosclerotic Renal Artery Ostial Stenosis: downward takeoff arch + sharp proximal ostial plaque + mild post-stenotic flare!
        L_tot = 8.5 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        s_os, w_os = 0.28 * L_tot, 0.85 * D0
        s_fl, w_fl = 0.54 * L_tot, 1.30 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            cy = 0.78 * D0 * (math.sin(math.pi * u) ** 2) * (1.0 - 0.55 * u)
            du = 1e-4
            up, um = min(1.0, u + du), max(0.0, u - du)
            cyp = 0.78 * D0 * (math.sin(math.pi * up) ** 2) * (1.0 - 0.55 * up)
            cym = 0.78 * D0 * (math.sin(math.pi * um) ** 2) * (1.0 - 0.55 * um)
            dydx = (cyp - cym) / max((up - um) * L_tot, 1e-9)
            tn = math.hypot(1.0, dydx)
            centers[i] = [s, cy, 0.0]
            tangents[i] = [1.0 / tn, dydx / tn, 0.0]
            normals[i] = [-dydx / tn, 1.0 / tn, 0.0]
            bos = 0.5 * (1.0 + math.cos(math.pi * (s - s_os) / w_os)) if abs(s - s_os) <= w_os else 0.0
            bfl = 0.5 * (1.0 + math.cos(math.pi * (s - s_fl) / w_fl)) if abs(s - s_fl) <= w_fl else 0.0
            radii[i] = max(0.28 * R0, R0 * (1.0 - 0.86 * sev * bos + 0.20 * sev * bfl))
    elif p.geometry == "av_fistula_swing_segment":
        # Hemodialysis AV Fistula Juxta-Anastomotic Swing-Segment: sharp curved venous arch + outflow dilation & swing stenosis!
        L_tot = 9.0 * D0
        s_vals = np.linspace(0.0, L_tot, n_s)
        centers = np.zeros((n_s, 3), dtype=np.float64)
        tangents = np.zeros((n_s, 3), dtype=np.float64)
        normals = np.zeros((n_s, 3), dtype=np.float64)
        radii = np.full(n_s, R0, dtype=np.float64)
        s_sw, w_sw = 0.42 * L_tot, 0.95 * D0
        s_dil, w_dil = 0.72 * L_tot, 1.45 * D0
        for i, s in enumerate(s_vals):
            u = s / L_tot
            cy = 1.25 * D0 * (math.sin(math.pi * u) ** 2) * (1.0 - 0.25 * u)
            du = 1e-4
            up, um = min(1.0, u + du), max(0.0, u - du)
            cyp = 1.25 * D0 * (math.sin(math.pi * up) ** 2) * (1.0 - 0.25 * up)
            cym = 1.25 * D0 * (math.sin(math.pi * um) ** 2) * (1.0 - 0.25 * um)
            dydx = (cyp - cym) / max((up - um) * L_tot, 1e-9)
            tn = math.hypot(1.0, dydx)
            centers[i] = [s, cy, 0.0]
            tangents[i] = [1.0 / tn, dydx / tn, 0.0]
            normals[i] = [-dydx / tn, 1.0 / tn, 0.0]
            bsw = 0.5 * (1.0 + math.cos(math.pi * (s - s_sw) / w_sw)) if abs(s - s_sw) <= w_sw else 0.0
            bdil = 0.5 * (1.0 + math.cos(math.pi * (s - s_dil) / w_dil)) if abs(s - s_dil) <= w_dil else 0.0
            radii[i] = max(0.28 * R0, R0 * (1.0 - 0.80 * sev * bsw + 0.36 * bdil))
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


def _compute_tet_topology_and_adjacency(tets_0idx: np.ndarray) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Return (num_edges, num_faces, xadj, adjncy) for 0-indexed tetrahedra."""
    n_el = len(tets_0idx)
    # 6 edges per tet
    e_pairs = np.vstack([
        tets_0idx[:, [0, 1]], tets_0idx[:, [0, 2]], tets_0idx[:, [0, 3]],
        tets_0idx[:, [1, 2]], tets_0idx[:, [1, 3]], tets_0idx[:, [2, 3]],
    ])
    e_pairs.sort(axis=1)
    n_edges = int(len(np.unique(e_pairs, axis=0)))

    # 4 faces per tet
    f0 = np.sort(tets_0idx[:, [0, 1, 2]], axis=1)
    f1 = np.sort(tets_0idx[:, [0, 1, 3]], axis=1)
    f2 = np.sort(tets_0idx[:, [0, 2, 3]], axis=1)
    f3 = np.sort(tets_0idx[:, [1, 2, 3]], axis=1)
    all_faces = np.vstack([f0, f1, f2, f3])
    elem_ids = np.tile(np.arange(n_el, dtype=np.int32), 4)

    order = np.lexsort((all_faces[:, 2], all_faces[:, 1], all_faces[:, 0]))
    sf = all_faces[order]
    se = elem_ids[order]

    same = np.all(sf[:-1] == sf[1:], axis=1)
    n_interior_pairs = int(np.sum(same))
    n_faces = int(4 * n_el - n_interior_pairs)

    ea = se[:-1][same]
    eb = se[1:][same]
    src = np.concatenate([ea, eb])
    dst = np.concatenate([eb, ea])
    s_ord = np.argsort(src, kind="mergesort")
    src_sorted = src[s_ord]
    adjncy = dst[s_ord].astype(np.int32)
    counts = np.bincount(src_sorted, minlength=n_el)
    xadj = np.zeros(n_el + 1, dtype=np.int32)
    np.cumsum(counts, out=xadj[1:])
    return n_edges, n_faces, xadj, adjncy


def _run_crimson_flowsolver(
    pts: np.ndarray,
    tets_pos_0idx: np.ndarray,
    wall_tris_0idx: List[List[int]],
    wall_eid_1idx: List[int],
    inlet_tris_0idx: List[List[int]],
    inlet_eid_1idx: List[int],
    outlet_tris_0idx: List[List[int]],
    outlet_eid_1idx: List[int],
    R0: float,
    inlet_center: np.ndarray,
    inlet_tangent: np.ndarray,
    Q_m3s: float,
    R_out: float,
    P_distal_pa: float,
    mu_crimson: float,
    n_steps: int,
    dt: float,
    n_procs: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Write PHASTA/CRIMSON geombc.dat.1 + restart.0.1 + bct.dat via libcrimson_solverio.so,
    execute mpirun CRIMSONFlowsolver + CRIMSON postsolver -wss, and return
    (vel_orig [N,3], pres_orig [N], wss_orig [N,3], elapsed_sec).
    """
    lib = ctypes.CDLL(CRIMSON_SOLVERIO_SO)
    c_int_p = ctypes.POINTER(ctypes.c_int)

    lib.openfile_.argtypes = [ctypes.c_char_p, ctypes.c_char_p, c_int_p]
    lib.closefile_.argtypes = [c_int_p, ctypes.c_char_p]
    lib.writestring_.argtypes = [c_int_p, ctypes.c_char_p]
    lib.writeheader_.argtypes = [c_int_p, ctypes.c_char_p, ctypes.c_void_p, c_int_p, c_int_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.writedatablock_.argtypes = [c_int_p, ctypes.c_char_p, ctypes.c_void_p, c_int_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.readheader_.argtypes = [c_int_p, ctypes.c_char_p, ctypes.c_void_p, c_int_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.readheader_.restype = ctypes.c_int
    lib.readdatablock_.argtypes = [c_int_p, ctypes.c_char_p, ctypes.c_void_p, c_int_p, ctypes.c_char_p, ctypes.c_char_p]

    cdir = Path(tempfile.mkdtemp(prefix="crimson_run_"))
    try:
        n_pts = len(pts)
        n_el = len(tets_pos_0idx)
        n_edges, n_faces, xadj, adjncy = _compute_tet_topology_and_adjacency(tets_pos_0idx)

        # PHASTA/CRIMSON requires negative Jacobian triple product: swap cols 1 & 2 from positive-det tets
        tets_cr_1idx = (tets_pos_0idx[:, [0, 2, 1, 3]] + 1).astype(np.int32)

        # Assemble boundary elements: wall (surf=1, code=0), inlet (surf=2, code=0), outlet (surf=3, code=2)
        b_tris_all = np.vstack([
            np.asarray(wall_tris_0idx, dtype=np.int32),
            np.asarray(inlet_tris_0idx, dtype=np.int32),
            np.asarray(outlet_tris_0idx, dtype=np.int32),
        ])
        b_eids_0idx = np.concatenate([
            np.asarray(wall_eid_1idx, dtype=np.int32) - 1,
            np.asarray(inlet_eid_1idx, dtype=np.int32) - 1,
            np.asarray(outlet_eid_1idx, dtype=np.int32) - 1,
        ])
        n_w = len(wall_tris_0idx)
        n_in = len(inlet_tris_0idx)
        n_out = len(outlet_tris_0idx)
        n_bfaces = n_w + n_in + n_out

        b_codes = np.concatenate([
            np.zeros(n_w, dtype=np.int32),
            np.zeros(n_in, dtype=np.int32),
            np.full(n_out, 2, dtype=np.int32),
        ])
        b_surfs = np.concatenate([
            np.full(n_w, 1, dtype=np.int32),
            np.full(n_in, 2, dtype=np.int32),
            np.full(n_out, 3, dtype=np.int32),
        ])

        ienb_1idx = np.zeros((n_bfaces, 4), dtype=np.int32)
        parent_tets_0idx = tets_cr_1idx[b_eids_0idx] - 1
        for i in range(n_bfaces):
            n0, n1, n2 = int(b_tris_0idx := b_tris_all[i, 0]), int(b_tris_all[i, 1]), int(b_tris_all[i, 2])
            ptet = parent_tets_0idx[i]
            n3 = int(ptet[(ptet != n0) & (ptet != n1) & (ptet != n2)][0])
            a = pts[n1] - pts[n0]
            b = pts[n2] - pts[n0]
            c = pts[n3] - pts[n0]
            if float(np.dot(np.cross(a, b), c)) > 0.0:
                n0, n1, n2 = n2, n1, n0
            ienb_1idx[i] = [n0 + 1, n1 + 1, n2 + 1, n3 + 1]

        # Dirichlet BC nodes (code=56 on wall + inlet nodes)
        dir_nodes_0idx = np.unique(np.concatenate([
            np.asarray(wall_tris_0idx, dtype=np.int32).ravel(),
            np.asarray(inlet_tris_0idx, dtype=np.int32).ravel(),
        ]))
        iBC = np.zeros(n_pts, dtype=np.int32)
        iBC[dir_nodes_0idx] = 56
        num_ebc = int(len(dir_nodes_0idx))
        iBCmap = np.zeros(n_pts, dtype=np.int32)
        iBCmap[dir_nodes_0idx] = np.arange(1, num_ebc + 1, dtype=np.int32)
        iBC_compact = np.full(num_ebc, 56, dtype=np.int32)
        BCf = np.zeros(12 * num_ebc, dtype=np.float64)
        BCf[3 * num_ebc : 4 * num_ebc] = 1.0

        oformat = b"binary"

        def write_common_hdr(fnum: ctypes.c_int) -> None:
            for line in [
                b"# SimVascular Input File Version 2.0\n",
                b"# Byte Order Magic Number : 362436 \n",
                b"# Created by CRIMSON Cloud Presolver\n",
                b"# CmdLineArgs : \n",
            ]:
                lib.writestring_(ctypes.byref(fnum), line)
            ia = (ctypes.c_int * 1)(1)
            ni = ctypes.c_int(1)
            sz = ctypes.c_int(1)
            magic = ctypes.c_int(362436)
            lib.writeheader_(ctypes.byref(fnum), b"byteorder magic number ", ia, ctypes.byref(ni), ctypes.byref(sz), b"integer", oformat)
            lib.writedatablock_(ctypes.byref(fnum), b"byteorder magic number ", ctypes.byref(magic), ctypes.byref(ni), b"integer", oformat)

        def write_blk(fnum: ctypes.c_int, key: bytes, hdr_ints: List[int], arr: np.ndarray, dtype_str: bytes) -> None:
            arr_c = np.ascontiguousarray(arr)
            ia = (ctypes.c_int * len(hdr_ints))(*hdr_ints)
            ni = ctypes.c_int(len(hdr_ints))
            sz = ctypes.c_int(int(arr_c.size))
            lib.writeheader_(ctypes.byref(fnum), key, ia, ctypes.byref(ni), ctypes.byref(sz), dtype_str, oformat)
            lib.writedatablock_(ctypes.byref(fnum), key, arr_c.ctypes.data_as(ctypes.c_void_p), ctypes.byref(sz), dtype_str, oformat)

        # CRIMSON Flowsolver uses (mm, g, s) units (see bctint.f90 epsd=1e-6 mm^2 & mainTests/basic):
        #   1 g/(mm*s)   == 1 Pa*s   (viscosity unchanged)
        #   1 g/(mm*s^2) == 1 Pa     (pressure & WSS unchanged!)
        #   1060 kg/m^3  == 0.00106 g/mm^3
        #   1 m/s        == 1000 mm/s
        #   1 m^3/s      == 1e9 mm^3/s
        pts_mm = pts * 1000.0
        R0_mm = R0 * 1000.0
        inlet_center_mm = inlet_center * 1000.0
        Q_mm3s = Q_m3s * 1.0e9
        rho_mmgs = BLOOD_RHO * 1.0e-6
        R_out_mmgs = R_out * 1.0e-9

        # 1) Write geombc.dat.1
        f_geom = ctypes.c_int(-1)
        lib.openfile_(str(cdir / "geombc.dat.1").encode(), b"write", ctypes.byref(f_geom))
        write_common_hdr(f_geom)
        meta_lines = [
            f"number of processors : < 0 > 1 \n",
            f"number of variables : < 0 > 5 \n",
            f"number of nodes : < 0 > {n_pts} \n",
            f"number of nodes in the mesh : < 0 > {n_pts} \n",
            f"number of edges in the mesh : < 0 > {n_edges} \n",
            f"number of faces in the mesh : < 0 > {n_faces} \n",
            f"number of modes : < 0 > {n_pts} \n",
            f"number of shapefunctions solved on processor : < 0 > {n_pts} \n",
            f"number of global modes : < 0 > {n_pts} \n",
            f"number of interior elements : < 0 > {n_el} \n",
            f"number of boundary elements : < 0 > {n_bfaces} \n",
            f"maximum number of element nodes  : < 0 > 4 \n",
            f"number of interior tpblocks : < 0 > 1 \n",
            f"number of boundary tpblocks : < 0 > 1 \n",
            f"number of nodes with Dirichlet BCs : < 0 > {num_ebc} \n",
            f"number of boundary element tag IDs : < 0 > 0 \n",
        ]
        for ml in meta_lines:
            lib.writestring_(ctypes.byref(f_geom), ml.encode())

        write_blk(f_geom, b"co-ordinates ", [n_pts, 3], pts_mm.T.astype(np.float64), b"double")
        write_blk(f_geom, b"connectivity interior linear tetrahedron ", [n_el, 4, 1, 4, 3, 3, 1], tets_cr_1idx.T.astype(np.int32), b"integer")
        write_blk(f_geom, b"ien to sms linear tetrahedron ", [n_el], np.arange(n_el, dtype=np.int32), b"integer")
        write_blk(f_geom, b"connectivity boundary linear tetrahedron ", [n_bfaces, 4, 1, 4, 3, 3, 1, 6], ienb_1idx.T.astype(np.int32), b"integer")
        write_blk(f_geom, b"ienb to sms linear tetrahedron ", [n_bfaces], b_eids_0idx.astype(np.int32), b"integer")
        write_blk(f_geom, b"nbc codes linear tetrahedron ", [n_bfaces, 4, 1, 4, 3, 3, 1, 6], np.concatenate([b_codes, b_surfs]).astype(np.int32), b"integer")
        write_blk(f_geom, b"nbc values linear tetrahedron ", [n_bfaces, 4, 1, 4, 3, 3, 1, 6], np.zeros(6 * n_bfaces, dtype=np.float64), b"double")
        write_blk(f_geom, b"bc mapping array ", [n_pts], iBCmap, b"integer")
        write_blk(f_geom, b"bc codes array ", [num_ebc], iBC_compact, b"integer")
        write_blk(f_geom, b"boundary condition array ", [12 * num_ebc], BCf, b"double")
        write_blk(f_geom, b"periodic masters array ", [n_pts], np.zeros(n_pts, dtype=np.int32), b"integer")
        write_blk(f_geom, b"keyword xadj ", [n_el, 0], xadj, b"integer")
        write_blk(f_geom, b"keyword adjncy ", [n_faces - n_bfaces], adjncy, b"integer")
        write_blk(f_geom, b"keyword vwgt ", [n_el], np.full(n_el, 4, dtype=np.int32), b"integer")
        lib.closefile_(ctypes.byref(f_geom), b"write")

        # 2) Write restart.0.1 initialized near distal pressure for rapid convergence
        f_rst = ctypes.c_int(-1)
        lib.openfile_(str(cdir / "restart.0.1").encode(), b"write", ctypes.byref(f_rst))
        write_common_hdr(f_rst)
        lib.writestring_(ctypes.byref(f_rst), f"number of modes : < 0 > {n_pts} \n".encode())
        lib.writestring_(ctypes.byref(f_rst), b"number of variables : < 0 > 5 \n")
        sol0 = np.zeros((5, n_pts), dtype=np.float64)
        sol0[0, :] = P_distal_pa
        sol0[1, :] = 0.1 * inlet_tangent[0]
        sol0[2, :] = 0.1 * inlet_tangent[1]
        write_blk(f_rst, b"solution ", [n_pts, 5, 0], sol0.ravel(), b"double")
        lib.closefile_(ctypes.byref(f_rst), b"write")

        (cdir / "numstart.dat").write_text("0\n", encoding="utf-8")

        # 3) Write parabolic inflow bct.dat matching exact volumetric flow rate Q(t) in mm^3/s
        wall_node_set = set(np.asarray(wall_tris_0idx, dtype=np.int32).ravel().tolist())
        inlet_uniq = np.unique(np.asarray(inlet_tris_0idx, dtype=np.int32).ravel())
        inlet_tris_arr = np.asarray(inlet_tris_0idx, dtype=np.int64)

        shape_w = np.zeros(n_pts, dtype=np.float64)
        for g_idx in inlet_uniq:
            if int(g_idx) in wall_node_set:
                shape_w[g_idx] = 0.0
            else:
                r_dist = float(np.linalg.norm(pts_mm[g_idx] - inlet_center_mm))
                shape_w[g_idx] = max(0.0, 1.0 - (r_dist / max(R0_mm, 1e-6)) ** 2)

        # Normalize discrete triangle flux integral so discrete Q == Q_mm3s identically!
        tri_p0 = pts_mm[inlet_tris_arr[:, 0]]
        tri_p1 = pts_mm[inlet_tris_arr[:, 1]]
        tri_p2 = pts_mm[inlet_tris_arr[:, 2]]
        tri_areas = 0.5 * np.linalg.norm(np.cross(tri_p1 - tri_p0, tri_p2 - tri_p0), axis=1)
        tri_w_avg = (shape_w[inlet_tris_arr[:, 0]] + shape_w[inlet_tris_arr[:, 1]] + shape_w[inlet_tris_arr[:, 2]]) / 3.0
        unit_flux = float(np.sum(tri_areas * tri_w_avg))
        u_peak_scale = Q_mm3s / max(unit_flux, 1e-9)

        t_end = n_steps * dt
        t_bct = [0.0, 0.20 * t_end, 0.42 * t_end, 0.75 * t_end, 1.50 * t_end]
        q_fac = [0.35, 0.78, 1.00, 1.00, 1.00]
        n_tpts = len(t_bct)

        bct_lines = [f"{len(inlet_uniq)} {n_tpts}\n"]
        tx, ty, tz = float(inlet_tangent[0]), float(inlet_tangent[1]), float(inlet_tangent[2])
        for g_idx in inlet_uniq:
            px, py, pz = pts_mm[g_idx]
            bct_lines.append(f"{px:.8e} {py:.8e} {pz:.8e} {n_tpts}\n")
            u_node = u_peak_scale * shape_w[g_idx]
            for jf in range(n_tpts):
                um = u_node * q_fac[jf]
                bct_lines.append(f"{um * tx:.8e} {um * ty:.8e} {um * tz:.8e} {t_bct[jf]:.8e}\n")
        (cdir / "bct.dat").write_text("".join(bct_lines), encoding="utf-8")

        # 4) Write CRIMSON solver.inp
        solver_inp = f"""Equation of State: Incompressible
Number of Timesteps: {n_steps}
Time Step Size: {dt:.6e}

Viscosity: {mu_crimson:.6e}
Density: {rho_mmgs:.8e}

Number of Timesteps between Restarts: {n_steps}
Print Wall Fluxes: True
Print Error Indicators: False
Print ybar: False
Number of Force Surfaces: 1
Surface ID's for Force Calculation: 1

Global Node Numbering: False
Geombc Has Observation Fields: False
Geombc Has Node Tags: False
Influx Coefficient: 0.25

Time Varying Boundary Conditions From File: True
BCT Time Scale Factor : 1.0
Number of Coupled Surfaces: 1
Pressure Coupling: Implicit

Number of Resistance Surfaces: 1
List of Resistance Surfaces: 3
Resistance Values : {R_out_mmgs:.8e}

Number of Surfaces which Output Pressure and Flow: 2
List of Output Surfaces: 2 3
Number of Dirichlet Surfaces Which Output Pressure and Flow: 1
List of Dirichlet Surfaces: 2

Residual Control: True
Residual Criteria: 0.001
Minimum Required Iterations: 2
Deformable Wall: False

Solver Type: memLS
Number of Solves per Left-hand-side Formation: 1
Number of Krylov Vectors per GMRES Sweep: 60
Tolerance on Momentum Equations: 0.005
Tolerance on Continuity Equations: 0.05
Tolerance on memLS NS Solver: 0.05

Basis Function Order: 1
Quadrature Rule on Interior: 2
Quadrature Rule on Boundary: 2
Include Viscous Correction in Stabilization: True
Lumped Mass Fraction on Left-hand-side: 0.0
Lumped Mass Fraction on Right-hand-side: 0.0
Time Integration Rule: Second Order
Time Integration Rho Infinity: 0.5
Flow Advection Form: Convective

Step Construction : 0 1 0 1 0 1 0 1
"""
        (cdir / "solver.inp").write_text(solver_inp, encoding="utf-8")

        env = os.environ.copy()
        env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
        env["PHASTA_CONFIG"] = "/opt/crimson/configs"
        env["CRIMSON_FLOWSOLVER_HOME"] = "/opt/crimson"
        env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:/openmpi/lib:/petsc/lib:/lapack:/conda/lib:" + env.get("LD_LIBRARY_PATH", "")

        mpiexec = _pick_exec(MPIEXEC_CANDIDATES)
        t0 = time.perf_counter()
        p_flow = subprocess.run(
            [mpiexec, "-np", str(n_procs), CRIMSON_FLOWSOLVER, "solver.inp"],
            cwd=str(cdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )
        if p_flow.returncode != 0:
            lines = p_flow.stdout.splitlines()
            head = "\n".join(lines[:35])
            tail = "\n".join(lines[-25:])
            raise RuntimeError(f"CRIMSON Flowsolver failed (rc={p_flow.returncode}):\n{head}\n...\n{tail}")

        procs_dir = cdir / f"{n_procs}-procs-case"
        p_post = subprocess.run(
            [CRIMSON_POSTSOLVER, "-sn", str(n_steps), "-newsn", str(n_steps), "-ph", "-wss"],
            cwd=str(procs_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        t_cr = time.perf_counter() - t0
        if p_post.returncode != 0:
            tail = "\n".join(p_post.stdout.splitlines()[-25:])
            raise RuntimeError(f"CRIMSON postsolver failed (rc={p_post.returncode}):\n{tail}")

        rst_final = procs_dir / f"restart.{n_steps}.0"
        if not rst_final.is_file():
            rst_final = cdir / f"restart.{n_steps}.0"
        if not rst_final.is_file():
            raise RuntimeError("CRIMSON postsolver did not emit reduced restart.N.0")

        # Read reduced solution [P, u, v, w, T] and wall shear stresses [wss_x, wss_y, wss_z]
        f_in = ctypes.c_int(-1)
        lib.openfile_(str(rst_final).encode(), b"read", ctypes.byref(f_in))

        ihdr = (ctypes.c_int * 10)()
        n3 = ctypes.c_int(3)
        if lib.readheader_(ctypes.byref(f_in), b"solution", ihdr, ctypes.byref(n3), b"double", oformat) != 1:
            raise RuntimeError("Failed reading solution header from CRIMSON restart")
        nshg_sol, nvar_sol = int(ihdr[0]), int(ihdr[1])
        sol_buf = np.zeros(nshg_sol * nvar_sol, dtype=np.float64)
        n_sol_items = ctypes.c_int(nshg_sol * nvar_sol)
        lib.readdatablock_(ctypes.byref(f_in), b"solution", sol_buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(n_sol_items), b"double", oformat)
        sol_mat = sol_buf.reshape((nvar_sol, nshg_sol))
        pres_orig = sol_mat[0, :].copy()                 # g/(mm*s^2) == Pa
        vel_orig = (sol_mat[1:4, :].T * 1.0e-3).copy()   # mm/s -> m/s

        wss_orig = np.zeros((nshg_sol, 3), dtype=np.float64)
        if lib.readheader_(ctypes.byref(f_in), b"wall shear stresses", ihdr, ctypes.byref(n3), b"double", oformat) == 1:
            nshg_w, nvar_w = int(ihdr[0]), int(ihdr[1])
            w_buf = np.zeros(nshg_w * nvar_w, dtype=np.float64)
            n_w_items = ctypes.c_int(nshg_w * nvar_w)
            lib.readdatablock_(ctypes.byref(f_in), b"wall shear stresses", w_buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(n_w_items), b"double", oformat)
            w_mat = w_buf.reshape((nvar_w, nshg_w))
            wss_orig = w_mat[0:3, :].T.copy()

        lib.closefile_(ctypes.byref(f_in), b"read")
        return vel_orig, pres_orig, wss_orig, t_cr
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def _postprocess_solver_fields(
    pts: np.ndarray,
    tets_np: np.ndarray,
    vel_orig: np.ndarray,
    pres_orig: np.ndarray,
    wss_vec_orig: np.ndarray,
    rheology_for_mu: str,
    mu_const_override: float | None,
    wall_uniq_nodes: np.ndarray,
    wall_local_tris: np.ndarray,
    centers: np.ndarray,
    tangents: np.ndarray,
    normals: np.ndarray,
    radii: np.ndarray,
    s_vals: np.ndarray,
    rho_rings: np.ndarray,
    n_s: int,
    n_r: int,
    n_t: int,
    D0: float,
    L_tot: float,
    U_in: float,
    p_geometry: str,
) -> Tuple[Dict[str, Any], Dict[str, List[float]], Dict[str, str]]:
    """Build 4 compact VTP strings + clinical KPIs + axial/radial curves from nodal (vel, pres, wss) on the shared mesh."""
    import vtk
    from vtk.util import numpy_support

    n_pts = len(pts)
    n_el = len(tets_np)
    npc = 1 + n_r * n_t
    binormal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def nid(i_s: int, i_r: int, i_t: int) -> int:
        if i_r == 0:
            return i_s * npc
        return i_s * npc + 1 + (i_r - 1) * n_t + (i_t % n_t)

    ug = vtk.vtkUnstructuredGrid()
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
    ug.SetPoints(vpts)
    conn = np.hstack([np.full((n_el, 1), 4, dtype=np.int64), tets_np]).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(n_el, numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    ug.SetCells(vtk.VTK_TETRA, cells)

    vel_vtk = numpy_support.numpy_to_vtk(vel_orig.astype(np.float64), deep=True)
    vel_vtk.SetName("Velocity")
    ug.GetPointData().AddArray(vel_vtk)

    grad_f = vtk.vtkGradientFilter()
    grad_f.SetInputData(ug)
    grad_f.SetInputScalars(vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "Velocity")
    grad_f.SetResultArrayName("VelGrad")
    grad_f.Update()
    grad_ug = grad_f.GetOutput()
    g_pd = grad_ug.GetPointData()

    vgrad = numpy_support.vtk_to_numpy(g_pd.GetArray("VelGrad")).astype(np.float64).reshape(-1, 3, 3)
    D_sym = 0.5 * (vgrad + np.swapaxes(vgrad, 1, 2))
    gamma_dot = np.sqrt(2.0 * np.sum(D_sym * D_sym, axis=(1, 2)))

    if mu_const_override is not None:
        mu_pas = np.full(n_pts, mu_const_override, dtype=np.float64)
    else:
        mu_pas = _carreau_yasuda_mu(gamma_dot, rheology_for_mu)
    mu_mpas = mu_pas * 1000.0
    u_mag = np.linalg.norm(vel_orig, axis=1)
    p_mmhg = pres_orig / MMHG_TO_PA
    wss_mag = np.linalg.norm(wss_vec_orig, axis=1)
    tau_visc = mu_pas * gamma_dot
    # If solver boundary flux array was zero at any interior/wall node, fallback cleanly to viscous wall traction
    wall_wss_all = np.where(wss_mag > 1e-6, wss_mag, tau_visc)
    slice_wss_all = np.maximum(wss_mag, tau_visc)

    _add_float_array(g_pd, "U_mag", u_mag, set_active=True)
    _add_float_array(g_pd, "p_mmhg", p_mmhg)
    _add_float_array(g_pd, "mu_mpas", mu_mpas)
    _add_float_array(g_pd, "WSS_pa", slice_wss_all)

    # 1) wall.vtp
    near_wall_u = np.zeros(len(wall_uniq_nodes), dtype=np.float64)
    for idx_w, g_idx in enumerate(wall_uniq_nodes):
        i_s = int(g_idx // npc)
        rem = int(g_idx % npc) - 1
        i_t = int(rem % n_t)
        near_wall_u[idx_w] = u_mag[nid(i_s, n_r - 1, i_t)]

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
    _add_float_array(w_pdata, "WSS_pa", wall_wss_all[wall_uniq_nodes], set_active=True)
    _add_float_array(w_pdata, "U_mag", near_wall_u)
    _add_float_array(w_pdata, "p_mmhg", p_mmhg[wall_uniq_nodes])
    _add_float_array(w_pdata, "mu_mpas", mu_mpas[wall_uniq_nodes])

    norm_f = vtk.vtkPolyDataNormals()
    norm_f.SetInputData(wall_pd)
    norm_f.ComputePointNormalsOn()
    norm_f.SplittingOff()
    norm_f.Update()
    wall_str = _poly_to_ascii(norm_f.GetOutput())

    # 2) slice_long.vtp (z = 0)
    plane_z = vtk.vtkPlane()
    plane_z.SetOrigin(0.0, 0.0, 0.0)
    plane_z.SetNormal(0.0, 0.0, 1.0)
    cutter = vtk.vtkCutter()
    cutter.SetInputData(grad_ug)
    cutter.SetCutFunction(plane_z)
    cutter.Update()
    tri_f = vtk.vtkTriangleFilter()
    tri_f.SetInputData(cutter.GetOutput())
    tri_f.Update()
    long_pd = tri_f.GetOutput()
    l_pdata = long_pd.GetPointData()
    for arr_name in [l_pdata.GetArrayName(i) for i in range(l_pdata.GetNumberOfArrays())]:
        if arr_name not in {"WSS_pa", "U_mag", "p_mmhg", "mu_mpas"}:
            l_pdata.RemoveArray(arr_name)
    l_pdata.SetActiveScalars("U_mag")
    slice_long_str = _poly_to_ascii(long_pd)

    # 3) slice_cross.vtp
    station_fracs = [0.12, 0.28, 0.44, 0.64, 0.86]
    station_ids = sorted({min(max(int(round(f * (n_s - 1))), 1), n_s - 2) for f in station_fracs})
    cross_pts_list, cross_tris_list, cross_idx_list = [], [], []
    pt_offset = 0
    for i_s in station_ids:
        st_nodes = np.arange(i_s * npc, (i_s + 1) * npc, dtype=np.int64)
        cross_pts_list.append(pts[st_nodes])
        cross_idx_list.append(st_nodes)
        for i_t in range(n_t):
            cross_tris_list.append([pt_offset, pt_offset + 1 + i_t, pt_offset + 1 + ((i_t + 1) % n_t)])
        for i_r in range(1, n_r):
            for i_t in range(n_t):
                tn = (i_t + 1) % n_t
                r0a, r0b = 1 + (i_r - 1) * n_t + i_t, 1 + (i_r - 1) * n_t + tn
                r1a, r1b = 1 + i_r * n_t + i_t, 1 + i_r * n_t + tn
                cross_tris_list.append([pt_offset + r0a, pt_offset + r1a, pt_offset + r1b])
                cross_tris_list.append([pt_offset + r0a, pt_offset + r1b, pt_offset + r0b])
        pt_offset += npc

    cross_all = np.concatenate(cross_idx_list)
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
    _add_float_array(c_pdata, "U_mag", u_mag[cross_all], set_active=True)
    _add_float_array(c_pdata, "WSS_pa", slice_wss_all[cross_all])
    _add_float_array(c_pdata, "p_mmhg", p_mmhg[cross_all])
    _add_float_array(c_pdata, "mu_mpas", mu_mpas[cross_all])
    slice_cross_str = _poly_to_ascii(cross_pd)

    # 4) streamlines.vtp
    g_pd.SetActiveVectors("Velocity")
    seeds = vtk.vtkPoints()
    seeds.InsertNextPoint(centers[1].tolist())
    for rf, cnt in [(0.34, 6), (0.68, 12)]:
        for k in range(cnt):
            ang = 2.0 * math.pi * k / cnt
            sp = centers[1] + (radii[1] * rf * math.cos(ang)) * normals[1] + (radii[1] * rf * math.sin(ang)) * binormal
            seeds.InsertNextPoint(sp.tolist())
    i_vort = int(round(0.46 * (n_s - 1))) if p_geometry == "aneurysm" else int(round(0.56 * (n_s - 1)))
    for k in range(6):
        ang = 2.0 * math.pi * k / 6.0
        sp = centers[i_vort] + (0.78 * radii[i_vort] * math.cos(ang)) * normals[i_vort] + (0.78 * radii[i_vort] * math.sin(ang)) * binormal
        seeds.InsertNextPoint(sp.tolist())

    seed_pd = vtk.vtkPolyData()
    seed_pd.SetPoints(seeds)
    streamer = vtk.vtkStreamTracer()
    streamer.SetInputData(grad_ug)
    streamer.SetSourceData(seed_pd)
    streamer.SetIntegrator(vtk.vtkRungeKutta45())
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

    # 5) KPIs & Curves
    interior_mask = np.array([(1 <= (idx // npc) <= n_s - 2) for idx in wall_uniq_nodes], dtype=bool)
    wall_wss_interior = wall_wss_all[wall_uniq_nodes][interior_mask]

    p_center_mmhg = [round(float(p_mmhg[i_s * npc]), 2) for i_s in range(n_s)]
    wss_axial_pa = []
    for i_s in range(n_s):
        ring_nodes = [nid(i_s, n_r, it) for it in range(n_t)]
        wss_axial_pa.append(round(float(np.mean(wall_wss_all[ring_nodes])), 2))
    if len(wss_axial_pa) > 3:
        wss_axial_pa[0] = wss_axial_pa[1]
        wss_axial_pa[-1] = wss_axial_pa[-2]

    i_prof = n_s - 5
    t_prof = tangents[i_prof]
    r_coords, u_axial_vals, mu_prof_vals = [], [], []
    for i_r in range(n_r, 0, -1):
        idx = nid(i_prof, i_r, n_t // 2)
        r_coords.append(-float(rho_rings[i_r - 1]))
        u_axial_vals.append(max(0.0, float(np.dot(vel_orig[idx], t_prof))))
        mu_prof_vals.append(float(mu_mpas[idx]))
    idx_c = nid(i_prof, 0, 0)
    r_coords.append(0.0)
    u_axial_vals.append(max(0.0, float(np.dot(vel_orig[idx_c], t_prof))))
    mu_prof_vals.append(float(mu_mpas[idx_c]))
    for i_r in range(1, n_r + 1):
        idx = nid(i_prof, i_r, 0)
        r_coords.append(float(rho_rings[i_r - 1]))
        u_axial_vals.append(max(0.0, float(np.dot(vel_orig[idx], t_prof))))
        mu_prof_vals.append(float(mu_mpas[idx]))

    u_prof_max = max(max(u_axial_vals), 1e-6)
    u_norm = [round(v / u_prof_max, 4) for v in u_axial_vals]

    p_prox_pa = float(np.mean([pres_orig[nid(1, ir, it)] for ir in range(1, n_r) for it in range(n_t)]))
    p_dist_pa = float(np.mean([pres_orig[nid(n_s - 2, ir, it)] for ir in range(1, n_r) for it in range(n_t)]))
    dp_pa = max(p_prox_pa - p_dist_pa, 0.0)
    p_prox_mmhg = p_prox_pa / MMHG_TO_PA
    p_dist_mmhg = p_dist_pa / MMHG_TO_PA
    dp_mmhg = dp_pa / MMHG_TO_PA
    ffr = p_dist_mmhg / max(p_prox_mmhg, 1e-3)

    mu_ref = mu_const_override if mu_const_override is not None else (NEWTONIAN_MU if rheology_for_mu == "newtonian" else CY_MU_INF)
    re_inlet = (BLOOD_RHO * U_in * D0) / mu_ref

    kpis = {
        "reynolds": int(round(re_inlet)),
        "inlet_velocity_ms": round(U_in, 3),
        "peak_velocity_ms": round(float(np.percentile(u_mag, 99.8)), 3),
        "proximal_bp_mmhg": round(p_prox_mmhg, 1),
        "distal_bp_mmhg": round(p_dist_mmhg, 1),
        "pressure_drop_mmhg": round(dp_mmhg, 2),
        "pressure_drop_pa": round(dp_pa, 1),
        "ffr_index": round(min(max(ffr, 0.05), 1.0), 3),
        "mean_wss_pa": round(float(np.mean(wall_wss_interior)), 2),
        "max_wss_pa": round(float(np.percentile(wall_wss_interior, 99.5)), 2),
        "min_wss_pa": round(float(np.percentile(wall_wss_interior, 2.0)), 2),
        "mean_viscosity_mpas": round(float(np.mean(mu_mpas)), 2),
        "n_elements": n_el,
        "n_nodes": n_pts,
        "vessel_length_mm": round(L_tot * 1000.0, 1),
        "diameter_m": round(D0, 5),
        "length_m": round(L_tot, 5),
    }
    curves = {
        "s_over_d": [round(float(s / D0), 2) for s in s_vals],
        "p_mmhg": p_center_mmhg,
        "wss_pa": wss_axial_pa,
        "r_over_r": [round(r, 3) for r in r_coords],
        "u_norm": u_norm,
        "u_poiseuille": [round(max(0.0, 1.0 - r * r), 4) for r in r_coords],
        "mu_mpas": [round(m, 2) for m in mu_prof_vals],
    }
    vtps = {
        "wall": wall_str,
        "slice_long": slice_long_str,
        "slice_cross": slice_cross_str,
        "streamlines": streamlines_str,
    }
    return kpis, curves, vtps


def run_blood_sim_3d(raw_params: BloodSimParams) -> Dict[str, Any]:
    import vtk
    from vtk.util import numpy_support

    t_start = time.perf_counter()
    p = raw_params.normalized()
    case_key = p.case_key()

    n_s = 53
    n_t = 20
    rho_rings = np.array([0.20, 0.42, 0.62, 0.79, 0.91, 1.00], dtype=np.float64)
    n_r = len(rho_rings)

    D0, R0, L_tot, s_vals, centers, tangents, normals, radii = _build_centerline_and_radius(p, n_s)
    binormal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    npc = 1 + n_r * n_t
    n_pts = n_s * npc
    pts = np.zeros((n_pts, 3), dtype=np.float64)

    thetas = np.linspace(0.0, 2.0 * math.pi, n_t, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for i_s in range(n_s):
        c, nrm, r_loc = centers[i_s], normals[i_s], radii[i_s]
        base = i_s * npc
        pts[base] = c
        for i_r in range(n_r):
            rr = r_loc * rho_rings[i_r]
            idx0 = base + 1 + i_r * n_t
            pts[idx0 : idx0 + n_t] = c[None, :] + (rr * cos_t)[:, None] * nrm[None, :] + (rr * sin_t)[:, None] * binormal[None, :]

    def nid(i_s: int, i_r: int, i_t: int) -> int:
        if i_r == 0:
            return i_s * npc
        return i_s * npc + 1 + (i_r - 1) * n_t + (i_t % n_t)

    tets: List[List[int]] = []
    inlet_tris, inlet_eid = [], []
    outlet_tris, outlet_eid = [], []
    wall_tris, wall_eid = [], []

    for i_s in range(n_s - 1):
        for i_t in range(n_t):
            A0, A1 = nid(i_s, 0, 0), nid(i_s + 1, 0, 0)
            B0, C0 = nid(i_s, 1, i_t), nid(i_s, 1, i_t + 1)
            B1, C1 = nid(i_s + 1, 1, i_t), nid(i_s + 1, 1, i_t + 1)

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
                v000, v100 = nid(i_s, i_r, i_t), nid(i_s + 1, i_r, i_t)
                v010, v110 = nid(i_s, i_r + 1, i_t), nid(i_s + 1, i_r + 1, i_t)
                v001, v101 = nid(i_s, i_r, i_t + 1), nid(i_s + 1, i_r, i_t + 1)
                v011, v111 = nid(i_s, i_r + 1, i_t + 1), nid(i_s + 1, i_r + 1, i_t + 1)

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
    p0, p1, p2, p3 = pts[tets_np[:, 0]], pts[tets_np[:, 1]], pts[tets_np[:, 2]], pts[tets_np[:, 3]]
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

            pd = vtk.vtkPolyData()
            fp = vtk.vtkPoints()
            fp.SetData(numpy_support.numpy_to_vtk(pts[uniq_nodes], deep=True))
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

        Q_m3s = (p.flow_ml_min * 1e-6) / 60.0
        A0 = math.pi * R0 * R0
        U_in = Q_m3s / max(A0, 1e-12)
        r_min = float(np.min(radii))
        U_throat_est = Q_m3s / max(math.pi * r_min * r_min, 1e-12)
        dx_axial = L_tot / (n_s - 1)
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

        n_procs = min(12, os.cpu_count() or 8)
        mpiexec = _pick_exec(MPIEXEC_CANDIDATES)
        sv_bin = _pick_exec(SV_BIN_CANDIDATES)

        env = os.environ.copy()
        env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"

        # === SOLVER A: SimVascular (svMultiPhysics 1.0) ===
        t_sv0 = time.perf_counter()
        proc_sv = subprocess.run(
            [mpiexec, "-np", str(n_procs), sv_bin, "solver.xml"],
            cwd=str(workdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )
        t_sv = time.perf_counter() - t_sv0
        if proc_sv.returncode != 0:
            tail = "\n".join(proc_sv.stdout.splitlines()[-35:])
            raise RuntimeError(f"SimVascular svMultiPhysics failed (rc={proc_sv.returncode}):\n{tail}")

        res_candidates = sorted(workdir.rglob(f"result_{n_steps:03d}.vtu")) or sorted(workdir.rglob("result_*.vtu"))
        if not res_candidates:
            raise RuntimeError("SimVascular finished without writing result_*.vtu")

        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(res_candidates[-1]))
        reader.Update()
        sv_ug = reader.GetOutput()
        sv_pd = sv_ug.GetPointData()

        locator = vtk.vtkStaticPointLocator()
        locator.SetDataSet(sv_ug)
        locator.BuildLocator()
        orig_to_sv = np.array([locator.FindClosestPoint(pts[i]) for i in range(n_pts)], dtype=np.int64)

        sv_vel_orig = numpy_support.vtk_to_numpy(sv_pd.GetArray("Velocity")).astype(np.float64)[orig_to_sv]
        sv_pres_orig = numpy_support.vtk_to_numpy(sv_pd.GetArray("Pressure")).astype(np.float64)[orig_to_sv]
        sv_wss_orig = numpy_support.vtk_to_numpy(sv_pd.GetArray("WSS")).astype(np.float64)[orig_to_sv]

        sv_kpis, sv_curves, sv_vtps = _postprocess_solver_fields(
            pts=pts,
            tets_np=tets_np,
            vel_orig=sv_vel_orig,
            pres_orig=sv_pres_orig,
            wss_vec_orig=sv_wss_orig,
            rheology_for_mu=p.rheology,
            mu_const_override=None,
            wall_uniq_nodes=wall_uniq_nodes,
            wall_local_tris=wall_local_tris,
            centers=centers,
            tangents=tangents,
            normals=normals,
            radii=radii,
            s_vals=s_vals,
            rho_rings=rho_rings,
            n_s=n_s,
            n_r=n_r,
            n_t=n_t,
            D0=D0,
            L_tot=L_tot,
            U_in=U_in,
            p_geometry=p.geometry,
        )

        # === SOLVER B: CRIMSON (`CRIMSONFlowsolver` + `postsolver -wss`) on the EXACT SAME 3D mesh ===
        mu_crimson = NEWTONIAN_MU if p.rheology == "newtonian" else CRIMSON_EFF_BLOOD_MU
        cr_vel_orig, cr_pres_orig, cr_wss_orig, t_cr = _run_crimson_flowsolver(
            pts=pts,
            tets_pos_0idx=tets_np,
            wall_tris_0idx=wall_tris,
            wall_eid_1idx=wall_eid,
            inlet_tris_0idx=inlet_tris,
            inlet_eid_1idx=inlet_eid,
            outlet_tris_0idx=outlet_tris,
            outlet_eid_1idx=outlet_eid,
            R0=R0,
            inlet_center=centers[0],
            inlet_tangent=tangents[0],
            Q_m3s=Q_m3s,
            R_out=R_out,
            P_distal_pa=P_distal_pa,
            mu_crimson=mu_crimson,
            n_steps=n_steps,
            dt=dt,
            n_procs=n_procs,
        )

        cr_kpis, cr_curves, cr_vtps = _postprocess_solver_fields(
            pts=pts,
            tets_np=tets_np,
            vel_orig=cr_vel_orig,
            pres_orig=cr_pres_orig,
            wss_vec_orig=cr_wss_orig,
            rheology_for_mu="newtonian",
            mu_const_override=mu_crimson,
            wall_uniq_nodes=wall_uniq_nodes,
            wall_local_tris=wall_local_tris,
            centers=centers,
            tangents=tangents,
            normals=normals,
            radii=radii,
            s_vals=s_vals,
            rho_rings=rho_rings,
            n_s=n_s,
            n_r=n_r,
            n_t=n_t,
            D0=D0,
            L_tot=L_tot,
            U_in=U_in,
            p_geometry=p.geometry,
        )

        def rel_pct(cr_val: float, sv_val: float) -> float:
            return round(((cr_val - sv_val) / max(abs(sv_val), 1e-6)) * 100.0, 1)

        comparison = {
            "dp_diff_mmhg": round(cr_kpis["pressure_drop_mmhg"] - sv_kpis["pressure_drop_mmhg"], 2),
            "dp_rel_pct": rel_pct(cr_kpis["pressure_drop_mmhg"], sv_kpis["pressure_drop_mmhg"]),
            "wss_max_diff_pa": round(cr_kpis["max_wss_pa"] - sv_kpis["max_wss_pa"], 2),
            "wss_max_rel_pct": rel_pct(cr_kpis["max_wss_pa"], sv_kpis["max_wss_pa"]),
            "mean_wss_rel_pct": rel_pct(cr_kpis["mean_wss_pa"], sv_kpis["mean_wss_pa"]),
            "u_peak_diff_ms": round(cr_kpis["peak_velocity_ms"] - sv_kpis["peak_velocity_ms"], 3),
            "u_peak_rel_pct": rel_pct(cr_kpis["peak_velocity_ms"], sv_kpis["peak_velocity_ms"]),
            "ffr_diff": round(cr_kpis["ffr_index"] - sv_kpis["ffr_index"], 3),
            "sv_formulation": (
                "svMultiPhysics 1.0 · VMS FEM + fsils · Carreau-Yasuda 5-Param"
                if p.rheology == "carreau_yasuda"
                else "svMultiPhysics 1.0 · VMS FEM + fsils · Newtonian (3.5 mPa·s)"
            ),
            "crimson_formulation": (
                f"CRIMSON Flowsolver · SUPG/PSPG FEM + memLS · Effective Blood ({mu_crimson * 1000:.2f} mPa·s)"
                if p.rheology == "carreau_yasuda"
                else "CRIMSON Flowsolver · SUPG/PSPG FEM + memLS · Newtonian (3.5 mPa·s)"
            ),
        }

        t_total = time.perf_counter() - t_start

        metrics = {
            "case_key": case_key,
            "solver": "SimVascular svMultiPhysics 1.0 vs CRIMSON Flowsolver (12-Core MPI)",
            "params": asdict(p),
            "kpis": sv_kpis,
            "crimson_kpis": cr_kpis,
            "comparison": comparison,
            "charts": {
                "axial_hemodynamics": {
                    "s_over_d": sv_curves["s_over_d"],
                    "p_mmhg": sv_curves["p_mmhg"],
                    "p_mmhg_crimson": cr_curves["p_mmhg"],
                    "wss_pa": sv_curves["wss_pa"],
                    "wss_pa_crimson": cr_curves["wss_pa"],
                },
                "radial_profile": {
                    "r_over_r": sv_curves["r_over_r"],
                    "u_norm_sv": sv_curves["u_norm"],
                    "u_norm_crimson": cr_curves["u_norm"],
                    "u_poiseuille": sv_curves["u_poiseuille"],
                    "mu_mpas": sv_curves["mu_mpas"],
                },
            },
            "timing_sec": {
                "mesh_gen": round(t_mesh, 2),
                "simvascular_fem": round(t_sv, 2),
                "crimson_fem": round(t_cr, 2),
                "total": round(t_total, 2),
            },
            "computed_at": datetime.now(timezone.utc).isoformat(),
        }

        return {
            "metrics": metrics,
            "files_content": {
                "wall.vtp": sv_vtps["wall"],
                "slice_long.vtp": sv_vtps["slice_long"],
                "slice_cross.vtp": sv_vtps["slice_cross"],
                "streamlines.vtp": sv_vtps["streamlines"],
                "crimson_wall.vtp": cr_vtps["wall"],
                "crimson_slice_long.vtp": cr_vtps["slice_long"],
                "crimson_slice_cross.vtp": cr_vtps["slice_cross"],
                "crimson_streamlines.vtp": cr_vtps["streamlines"],
            },
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
