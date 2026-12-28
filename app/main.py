"""FastAPI backend for the React dashboard.

A thin HTTP layer over the existing `core/` and `adapters/` modules, which stay
unchanged. GET endpoints are read-only views of saved data. Only POST /api/run calls a model, on a synthetic case.

Endpoints that expose matter data need `?actor_id=` (nisha, arjun, meera, kavya, dev or
farah). That picks a scenario actor for the permission checks. It is not a login, which
the assignment does not require, so keep this server on localhost.

Run from the repo root:  python -m uvicorn app.main:app --reload --port 8000
"""
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel

from app import results, runner, workspace
from core.permissions import ActorProfile

app = FastAPI(title="VAIDH Legal Copilot API", version="0.1.0")

# Local React dev servers (Vite and Create React App defaults).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:3000", "http://127.0.0.1:3000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


class RunRequest(BaseModel):
    case_id: str
    strategy: str = "O-D"


@app.get("/api/cases")
def cases() -> list:
    return runner.case_list()


@app.post("/api/run")
def run_case(request: RunRequest) -> dict:
    """The one endpoint that calls a model. It runs a synthetic common case in a fresh sandbox."""
    try:
        return runner.run(request.case_id, request.strategy)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except runner.Busy:
        raise HTTPException(status_code=409, detail="A run is already in progress")


class WorkspaceRequest(BaseModel):
    actor_id: str
    action_id: str = ""
    remind_at: str = ""
    model_turns: bool = False
    strategy: str = "W-C"


def _workspace_call(call) -> dict:
    try:
        return call()
    except workspace.Refused as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except RuntimeError as exc:  # the model could not be reached; nothing was applied
        raise HTTPException(status_code=502, detail=str(exc)[:200])


@app.get("/api/matter-a")
def matter_a(actor_id: str) -> dict:
    actor = results.get_actor(actor_id)
    if actor is None:
        raise HTTPException(status_code=403, detail="unknown actor")
    return results.matter_a(actor)


@app.get("/api/workspace")
def workspace_view(actor_id: str) -> dict:
    return _workspace_call(lambda: workspace.view(actor_id))


@app.post("/api/workspace/{operation}")
def workspace_change(operation: str, request: WorkspaceRequest) -> dict:
    """Interactive controls over a separate sandbox workspace (see app/workspace.py)."""
    r = request
    calls = {
        "reset": lambda: workspace.reset(r.actor_id),
        "step": lambda: workspace.step(r.actor_id, r.model_turns, r.strategy),
        "propose": lambda: workspace.propose(r.actor_id, r.remind_at),
        "approve": lambda: workspace.decide(r.actor_id, r.action_id, True),
        "cancel": lambda: workspace.decide(r.actor_id, r.action_id, False),
        "execute": lambda: workspace.execute(r.actor_id, r.action_id),
    }
    if operation not in calls:
        raise HTTPException(status_code=404, detail="unknown operation")
    return _workspace_call(calls[operation])


def current_actor(actor_id: str) -> ActorProfile:
    actor = results.get_actor(actor_id)
    if actor is None:
        raise HTTPException(status_code=403, detail="Unknown actor_id")
    return actor


Actor = Annotated[ActorProfile, Depends(current_actor)]


@app.get("/api/orchestration")
def orchestration() -> dict:
    return results.orchestration()


@app.get("/api/memory")
def memory(actor: Actor) -> dict:
    return results.memory_section(actor)


@app.get("/api/investigation")
def investigation(actor: Actor) -> dict:
    return results.investigation(actor)


@app.get("/api/workflow")
def workflow(actor: Actor) -> dict:
    return results.workflow_section(actor)


@app.get("/api/evaluation")
def evaluation() -> dict:
    return results.evaluation()
