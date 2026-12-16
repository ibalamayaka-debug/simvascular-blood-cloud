"""
Modal Serverless 12-Core MPI SimVascular (`svMultiPhysics`) Engine for 3D Human Blood Flow Simulation.
Solves 34,320 boundary-layer-clustered 3D tetrahedral finite elements with Carreau-Yasuda non-Newtonian blood rheology.
"""

import os
from pathlib import Path

import modal

app = modal.App("simvascular-blood-3d")

image = (
    modal.Image.from_registry("simvascular/solver:latest")
    .pip_install("vtk")
    .pip_install("fastapi", "uvicorn")
    .add_local_file(str(Path(__file__).with_name("simvascular_solver.py")), "/app/simvascular_solver.py")
)


@app.function(
    image=image,
    cpu=12.0,
    memory=8192,
    timeout=360,
    scaledown_window=45,
    secrets=[modal.Secret.from_name("pipe-calc3d-secrets")],
)
@modal.asgi_app()
def fastapi_app():
    import sys

    sys.path.insert(0, "/app")
    from fastapi import Body, FastAPI, Header, HTTPException
    from simvascular_solver import BloodSimParams, run_blood_sim_3d

    web_app = FastAPI(title="3D Human Blood Flow Hemodynamics — SimVascular svMultiPhysics MPI")

    @web_app.get("/health")
    def health():
        return {
            "status": "ok",
            "engine": "simvascular-svmultiphysics-12core-mpi",
            "elements": "34.3k-tet-boundary-layer",
            "rheology": ["carreau_yasuda", "newtonian"],
        }

    @web_app.post("/simulate")
    def simulate(payload: dict = Body(...), authorization: str | None = Header(default=None)):
        expected = os.environ.get("COMPUTE_AUTH_TOKEN", "")
        if expected and (not authorization or authorization != f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            params = BloodSimParams(
                geometry=str(payload.get("geometry", "stenosis")),
                diameter_mm=float(payload.get("diameter_mm", 6.5)),
                severity_pct=float(payload.get("severity_pct", 55.0)),
                flow_ml_min=float(payload.get("flow_ml_min", 400.0)),
                rheology=str(payload.get("rheology", "carreau_yasuda")),
                distal_bp_mmhg=float(payload.get("distal_bp_mmhg", 85.0)),
            )
            return run_blood_sim_3d(params)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    return web_app
