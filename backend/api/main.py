"""FastAPI app: thin HTTP routes over ``backend.api.service``.

Endpoints:
* ``GET  /api/health``  -- liveness + which LLM provider is configured.
* ``POST /api/analyze`` -- run one agent trajectory and return the
  completed trajectory (CLAUDE.md section 16 reproducibility data),
  shaped for the frontend timeline view. The run is also saved.
* ``GET  /api/runs``          -- summaries of every saved run, newest first.
* ``GET  /api/runs/{run_id}`` -- one saved run: its summary and the response
  ``/api/analyze`` returned for it.

Streaming is not implemented yet (CLAUDE.md section 11: HTTP-only first).
The response already contains the ordered ``events`` list that a future
WebSocket/SSE endpoint would forward incrementally, so no redesign of the
Agent core will be needed to add it later.
"""

from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()  # loads .env into os.environ if present; safe no-op otherwise

from backend.api import service
from backend.api.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse, SystemsResponse

app = FastAPI(title="Adaptive Data Analysis Agent API", version="0.1.0")

# Dev-only: the Vite dev server runs on a different origin than uvicorn.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts", StaticFiles(directory=str(service.PLOTS_DIR)), name="artifacts")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return service.get_health()


@app.get("/api/systems", response_model=SystemsResponse)
def systems() -> SystemsResponse:
    return service.list_systems()


@app.get("/api/runs")
def runs() -> list[dict]:
    return service.list_runs()


@app.get("/api/runs/{run_id}")
def run(run_id: str) -> dict:
    try:
        return service.get_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    try:
        return service.run_analysis(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface unexpected agent-run failures as 500s
        raise HTTPException(status_code=500, detail=f"analysis failed: {exc}") from exc
