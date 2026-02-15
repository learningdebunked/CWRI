import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
LOGS_DIR = PROJECT_ROOT / "results"

app = FastAPI(title="CVD Risk Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if DASHBOARD_DIR.exists():
    app.mount("/dashboard", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")

if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR), html=False), name="results")


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/api/upload")
async def upload_results(
    summary: Optional[UploadFile] = File(default=None),
    feature_importance: Optional[UploadFile] = File(default=None),
    intervention_effects: Optional[UploadFile] = File(default=None),
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    saved = []
    if summary is not None:
        target = RESULTS_DIR / "analysis_summary.json"
        with target.open("wb") as f:
            shutil.copyfileobj(summary.file, f)
        saved.append(str(target))

    if feature_importance is not None:
        target = RESULTS_DIR / "feature_importance.csv"
        with target.open("wb") as f:
            shutil.copyfileobj(feature_importance.file, f)
        saved.append(str(target))

    if intervention_effects is not None:
        target = RESULTS_DIR / "intervention_effects.csv"
        with target.open("wb") as f:
            shutil.copyfileobj(intervention_effects.file, f)
        saved.append(str(target))

    return {"saved": saved}


@app.post("/api/run-analysis")
def run_analysis():
    script = PROJECT_ROOT / "scripts" / "run_analysis.py"
    if not script.exists():
        return JSONResponse(status_code=404, content={"error": "run_analysis.py not found"})

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "last_run.log"

    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )

    combined = "".join([
        result.stdout or "",
        "\n--- STDERR ---\n",
        result.stderr or "",
    ])

    log_path.write_text(combined)

    log_excerpt = "\n".join(combined.splitlines()[-40:]) if combined else ""
    payload = {
        "exit_code": result.returncode,
        "log_path": str(log_path),
        "log_excerpt": log_excerpt,
        "completed_at": datetime.utcnow().isoformat() + "Z",
    }

    if result.returncode != 0:
        return JSONResponse(status_code=500, content={"error": "Analysis failed", **payload})

    return payload


@app.get("/")
def root():
    return JSONResponse(
        content={
            "message": "CVD Risk Dashboard API is running.",
            "dashboard": "/dashboard/",
            "results": "/results/",
        }
    )
