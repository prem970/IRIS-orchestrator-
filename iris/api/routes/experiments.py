"""IRIS API — Experiment Routes"""
from __future__ import annotations
import asyncio
from fastapi import APIRouter, BackgroundTasks, Request
from pydantic import BaseModel
from typing import Any

router = APIRouter()
_experiments: dict[str, dict[str, Any]] = {}


class ExperimentRequest(BaseModel):
    experiment_type: str   # progressive | component | experience | communication | stopping | resources
    benchmark: str = "custom"
    n_tasks: int = 5
    variants: list[str] = []


@router.post("/")
async def run_experiment(req: ExperimentRequest, background_tasks: BackgroundTasks, request: Request):
    """Launch an ablation experiment in the background."""
    import uuid, time
    exp_id = str(uuid.uuid4())
    _experiments[exp_id] = {
        "exp_id": exp_id,
        "type": req.experiment_type,
        "benchmark": req.benchmark,
        "n_tasks": req.n_tasks,
        "status": "pending",
        "started_at": time.time(),
        "results": [],
    }

    async def _run_exp():
        _experiments[exp_id]["status"] = "running"
        try:
            from iris.experiments.ablation_progressive import _load_tasks, run_variant, VARIANTS
            tasks = _load_tasks(req.benchmark, req.n_tasks)
            results = []

            if req.experiment_type == "progressive":
                variants_to_run = [(k, v) for k, v in VARIANTS.items()
                                   if not req.variants or k in req.variants]
                for v_name, v_cfg in variants_to_run:
                    agg = await run_variant(v_name, v_cfg, tasks)
                    results.append(agg.to_dict())
                    await request.app.state.ws_manager.broadcast({
                        "event": "experiment_variant_complete",
                        "exp_id": exp_id,
                        "variant": v_name,
                        "aggregate": agg.to_dict(),
                    })

            elif req.experiment_type == "experience":
                from iris.experiments.ablation_experience import run_experience_ablation
                r = await run_experience_ablation(tasks)
                results = [r["cold"], r["warm"]]

            elif req.experiment_type == "communication":
                from iris.experiments.ablation_communication import run_comm_ablation
                aggs = await run_comm_ablation(tasks)
                results = [a.to_dict() for a in aggs]

            elif req.experiment_type == "stopping":
                from iris.experiments.ablation_stopping import run_stopping_ablation
                aggs = await run_stopping_ablation(tasks)
                results = [a.to_dict() for a in aggs]

            elif req.experiment_type == "resources":
                from iris.experiments.ablation_resources import run_resource_ablation
                aggs = await run_resource_ablation(tasks)
                results = [a.to_dict() for a in aggs]

            _experiments[exp_id]["status"] = "completed"
            _experiments[exp_id]["results"] = results
            await request.app.state.ws_manager.broadcast({
                "event": "experiment_complete",
                "exp_id": exp_id,
                "results": results,
            })
        except Exception as exc:
            _experiments[exp_id]["status"] = "error"
            _experiments[exp_id]["error"] = str(exc)

    background_tasks.add_task(_run_exp)
    return {"exp_id": exp_id, "status": "pending"}


@router.get("/")
async def list_experiments():
    return list(_experiments.values())


@router.get("/{exp_id}")
async def get_experiment(exp_id: str):
    return _experiments.get(exp_id, {"error": "not found"})
