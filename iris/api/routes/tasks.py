"""IRIS API — Task Routes"""
from __future__ import annotations
import uuid
from fastapi import APIRouter, Request, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Any

router = APIRouter()

# In-memory task registry for active/completed tasks
_tasks: dict[str, dict[str, Any]] = {}


class TaskRequest(BaseModel):
    task: str
    task_type: str = "general"
    constraints: dict[str, Any] = {}


class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str


@router.post("/", response_model=TaskResponse)
async def submit_task(
    req: TaskRequest,
    background_tasks: BackgroundTasks,
    request: Request,
):
    """Submit a new task to IRIS. Returns a task_id immediately; execution is async."""
    task_id = str(uuid.uuid4())
    _tasks[task_id] = {"task_id": task_id, "status": "pending", "task": req.task}

    async def _run():
        _tasks[task_id]["status"] = "running"
        try:
            orchestrator = request.app.state.orchestrator
            result = await orchestrator.run(
                task=req.task,
                task_type=req.task_type,
                constraints=req.constraints,
                task_id=task_id,
            )
            _tasks[task_id]["status"] = "completed"
            _tasks[task_id]["result"] = {
                "answer": result["answer"],
                "success": result["success"],
                "orchestration": result["orchestration"],
                "verification": result["verification"],
                "metrics": {
                    "total_tokens": result["metrics"].total_tokens,
                    "latency_seconds": result["metrics"].latency_seconds,
                    "composite_score": result["metrics"].composite_score,
                    "rounds": result["metrics"].rounds,
                    "agents_used": result["metrics"].agents_used,
                },
                "communication": result["communication"],
                "trace_id": result["trace_id"],
            }
        except Exception as exc:
            _tasks[task_id]["status"] = "error"
            _tasks[task_id]["error"] = str(exc)

    background_tasks.add_task(_run)
    return TaskResponse(task_id=task_id, status="pending", message="Task submitted")


@router.get("/{task_id}")
async def get_task(task_id: str):
    """Get status and result of a submitted task."""
    task = _tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task


@router.get("/")
async def list_tasks():
    """List all submitted tasks."""
    return list(_tasks.values())


@router.delete("/{task_id}")
async def delete_task(task_id: str):
    if task_id in _tasks:
        del _tasks[task_id]
    return {"deleted": task_id}
