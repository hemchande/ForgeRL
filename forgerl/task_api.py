"""HTTP binding for registered tasks. Internal development API, not public ingress."""
import os
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from .task_handlers import registry
from .task_runtime import Dispatcher
from .task_services import Services, LocalArtifacts

@asynccontextmanager
async def lifespan(app):
    enabled = os.getenv("FORGERL_TASKS","rollout,normalize").split(",")
    app.state.dispatcher = Dispatcher(registry, Services(LocalArtifacts(os.getenv("FORGERL_ARTIFACTS","artifacts"))), enabled)
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health():
    return {"status":"ok"}

@app.get("/tasks")
async def tasks():
    return list(app.state.dispatcher.specs)

@app.post("/tasks/{name}")
async def invoke(name: str, payload: dict):
    if name not in app.state.dispatcher.specs:
        raise HTTPException(404,"unknown task")
    try:
        return await app.state.dispatcher.dispatch(name,payload)
    except (ValueError, KeyError) as e:
        raise HTTPException(400,"invalid task payload") from e
    except TimeoutError as e:
        raise HTTPException(504,"task timed out") from e
