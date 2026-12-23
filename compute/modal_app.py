"""
Modal Serverless 12-Core MPI Dual Cardiovascular Solver Engine:
  - SimVascular (`svMultiPhysics 1.0`, `simvascular/solver:latest`)
  - CRIMSON (`CRIMSONFlowsolver` + `postsolver -wss`, compiled from `carthurs/CRIMSONFlowsolver`)
Solves identical 34,320-tet 3D arterial meshes head-to-head for direct clinical benchmark comparison.
"""

import os
from pathlib import Path

import modal

app = modal.App("simvascular-blood-3d")

HERE = Path(__file__).parent

image = (
    modal.Image.from_registry("simvascular/solver:latest")
    .apt_install(
        "git",
        "build-essential",
        "gfortran",
        "libboost-dev",
        "libboost-filesystem-dev",
        "libboost-thread-dev",
        "libboost-system-dev",
        "zlib1g-dev",
    )
    .add_local_file(str(HERE / "build_crimson.sh"), "/tmp/build_crimson.sh", copy=True)
    .run_commands("bash /tmp/build_crimson.sh")
    .pip_install("vtk", "fastapi", "uvicorn")
    .run_commands("ln -sf /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /conda/lib/libstdc++.so.6")
    .add_local_file(str(HERE / "simvascular_solver.py"), "/app/simvascular_solver.py")
)


@app.function(
    image=image,
    cpu=12.0,
    memory=8192,
    timeout=360,
    scaledown_window=60,
    secrets=[modal.Secret.from_name("pipe-calc3d-secrets")],
)
@modal.asgi_app()
def fastapi_app():
    import sys

    sys.path.insert(0, "/app")
    from fastapi import Body, FastAPI, Header, HTTPException
    from simvascular_solver import BloodSimParams, run_blood_sim_3d

    web_app = FastAPI(title="3D Human Blood Flow Benchmark — SimVascular vs CRIMSON (12-Core MPI)")

    @web_app.get("/health")
    def health():
        return {
            "status": "ok",
            "rev": "v7-carotidbulb-tripletandem",
            "engines": [
                "simvascular-svmultiphysics-1.0-12core-mpi",
                "crimson-flowsolver-memls-12core-mpi",
            ],
            "elements": "34.3k-tet-boundary-layer",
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
