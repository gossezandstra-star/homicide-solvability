"""Lightweight REST API around the solvability model (FastAPI, lecture 14).

Start locally::

    uvicorn app.main:app --port 8000

or with Docker / Kubernetes (see README). Interactive docs: http://localhost:8000/docs

Endpoints
---------
GET  /          -- web form: fill in a case and see its risk and reason codes
GET  /options   -- the values the model knows per input (for the form)
GET  /health    -- liveness check for uptime monitoring and the Kubernetes probes
GET  /metrics   -- the four golden signals (latency, traffic, errors, saturation) plus
                   the share of flagged cases, to spot prediction drift (lecture 17)
POST /predict   -- one or more cases in (at most MAX_CASES), probabilities and flags out;
                   with ``?explain=true`` also the top 3 inputs that raise each case's risk

Security: set the environment variable ``API_KEY`` to require the header
``X-API-Key: <key>`` on /predict and /metrics. The service stores no case data on disk;
it keeps only the last 5,000 predicted probabilities in memory for monitoring.
"""

from __future__ import annotations

import os
import secrets
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

try:                      # Unix only; on Windows the saturation metrics are reported as None
    import resource
except ImportError:       # pragma: no cover
    resource = None

from homicide.predict import SolvabilityModel

MODEL_PATH = Path(os.environ.get("MODEL_PATH", Path(__file__).resolve().parents[1]
                                 / "models" / "best_model.joblib"))

STATIC = Path(__file__).resolve().parent / "static"
API_KEY = os.environ.get("API_KEY")                  # unset = no key needed (local demo)
MAX_CASES = int(os.environ.get("MAX_CASES", "1000"))  # per request, protects the service

app = FastAPI(title="Homicide solvability API", version="1.0.0")
model = SolvabilityModel(MODEL_PATH)
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_key(key: str | None = Security(key_header)) -> None:
    """Reject the request when an API key is configured and the header does not match."""
    if API_KEY and not (key and secrets.compare_digest(key, API_KEY)):
        raise HTTPException(status_code=401, detail="missing or invalid API key")

STARTED = time.time()
STATS = {"requests": 0, "errors": 0, "cases_scored": 0, "cases_flagged": 0}
LATENCIES_MS: deque[float] = deque(maxlen=1000)     # last 1000 requests
P_UNSOLVED: deque[float] = deque(maxlen=5000)       # last 5000 predictions


class Case(BaseModel):
    """Information that is known when a homicide case is opened."""
    model_config = ConfigDict(populate_by_name=True)

    year: int = Field(alias="Year", ge=1900, le=2100, examples=[2014])
    month: str = Field("Unknown", alias="Month", examples=["July"])
    state: str = Field(alias="State", examples=["Indiana"])
    city: str = Field("Unknown", alias="City", examples=["Lake"])
    agency_code: str = Field("Unknown", alias="Agency Code", examples=["IN04500"])
    agency_type: str = Field("Unknown", alias="Agency Type", examples=["Municipal Police"])
    crime_type: str = Field("Murder or Manslaughter", alias="Crime Type")
    victim_sex: str = Field("Unknown", alias="Victim Sex", examples=["Female"])
    victim_age: float | None = Field(None, alias="Victim Age", ge=0, le=120, examples=[31])
    victim_race: str = Field("Unknown", alias="Victim Race", examples=["Black"])
    victim_ethnicity: str = Field("Unknown", alias="Victim Ethnicity")
    weapon: str = Field("Unknown", alias="Weapon", examples=["Strangulation"])
    victim_count: int = Field(0, alias="Victim Count", ge=0, le=100,
                              description="additional victims")
    record_source: str = Field("FBI", alias="Record Source")


class Factor(BaseModel):
    """One input that raises the predicted risk of a case (reason code)."""
    input: str
    value: str
    effect: float = Field(description="drop in p_unsolved when this input is set to unknown")


class Prediction(BaseModel):
    """Model output for one case."""
    p_unsolved: float
    p_solved: float
    likely_to_go_cold: bool
    top_factors: list[Factor] | None = None


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Record latency, traffic and errors for every request."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        STATS["errors"] += 1
        raise
    if request.url.path not in ("/metrics", "/health"):
        STATS["requests"] += 1
        LATENCIES_MS.append((time.perf_counter() - start) * 1000)
        if response.status_code >= 400:
            STATS["errors"] += 1
    return response


@app.get("/health")
def health() -> dict:
    """Liveness check."""
    return {"status": "ok", "model": model.name, "threshold": model.threshold,
            "api_key_required": bool(API_KEY)}


@app.get("/", include_in_schema=False)
def form() -> FileResponse:
    """Web form for one case (static page that calls /options and /predict)."""
    return FileResponse(STATIC / "index.html")


@app.get("/lookup.json", include_in_schema=False)
def lookup() -> FileResponse:
    """States, counties and agencies from the training years (see homicide.lookup)."""
    if not (STATIC / "lookup.json").exists():
        raise HTTPException(status_code=404, detail="run python -m homicide.lookup first")
    return FileResponse(STATIC / "lookup.json", media_type="application/json")


@app.get("/options")
def options() -> dict:
    """Values the model knows for every one-hot input, plus the decision threshold."""
    return {"categories": model.categories(), "threshold": model.threshold}


def _saturation() -> dict:
    """Peak memory and CPU time of this process (Unix); None where not available."""
    if resource is None:
        return {"max_memory_mb": None, "cpu_seconds": None}
    usage = resource.getrusage(resource.RUSAGE_SELF)
    scale = 1024 * 1024 if sys.platform == "darwin" else 1024   # bytes on macOS, KiB on Linux
    return {"max_memory_mb": usage.ru_maxrss / scale,
            "cpu_seconds": usage.ru_utime + usage.ru_stime}


@app.get("/metrics", dependencies=[Depends(check_key)])
def metrics() -> dict:
    """Four golden signals plus prediction statistics."""
    uptime = time.time() - STARTED
    lat = np.array(LATENCIES_MS) if LATENCIES_MS else np.array([0.0])
    return {
        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                       "max": float(lat.max())},
        "traffic": {"requests": STATS["requests"], "cases_scored": STATS["cases_scored"],
                    "requests_per_minute": STATS["requests"] / max(uptime / 60, 1e-9)},
        "errors": {"count": STATS["errors"],
                   "rate": STATS["errors"] / max(STATS["requests"], 1)},
        "saturation": _saturation(),
        "predictions": {"mean_p_unsolved": float(np.mean(P_UNSOLVED)) if P_UNSOLVED else None,
                        "flag_rate": STATS["cases_flagged"] / max(STATS["cases_scored"], 1)},
        "uptime_seconds": uptime,
    }


@app.post("/predict", response_model=list[Prediction], dependencies=[Depends(check_key)])
def predict(cases: list[Case], explain: bool = False) -> list[Prediction]:
    """Score one or more cases; ``explain=true`` adds reason codes per case."""
    if not cases or len(cases) > MAX_CASES:
        raise HTTPException(status_code=422, detail=f"send between 1 and {MAX_CASES} cases")
    df = pd.DataFrame([c.model_dump(by_alias=True) for c in cases])
    df["Victim Age"] = df["Victim Age"].fillna(998)       # 998 = unknown in the SHR coding
    result = model.predict(df)
    STATS["cases_scored"] += len(result)
    STATS["cases_flagged"] += int(result["likely_to_go_cold"].sum())
    P_UNSOLVED.extend(result["p_unsolved"].tolist())
    factors = model.explain(df) if explain else [None] * len(result)
    return [Prediction(p_unsolved=r.p_unsolved, p_solved=r.p_solved,
                       likely_to_go_cold=bool(r.likely_to_go_cold), top_factors=f)
            for r, f in zip(result.itertuples(), factors)]
