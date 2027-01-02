"""IRIS API — Metrics & Experience Memory Routes"""
from __future__ import annotations
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/store/stats")
async def store_stats(request: Request):
    """Get experience memory statistics."""
    store = request.app.state.store
    return store.stats()


@router.get("/store/traces")
async def list_traces(request: Request, limit: int = 50, task_type: str | None = None):
    """List stored orchestration traces."""
    store = request.app.state.store
    traces = await store.get_all()
    if task_type:
        traces = [t for t in traces if t.task_type == task_type]
    traces.sort(key=lambda t: t.created_at, reverse=True)
    return [t.to_dict() for t in traces[:limit]]


@router.get("/store/traces/{trace_id}")
async def get_trace(trace_id: str, request: Request):
    """Get a single orchestration trace."""
    store = request.app.state.store
    trace = await store.get(trace_id)
    return trace.to_dict() if trace else {"error": "not found"}


@router.post("/store/search")
async def search_traces(request: Request, body: dict):
    """Semantic search over experience memory."""
    store = request.app.state.store
    query = body.get("query", "")
    top_k = body.get("top_k", 5)
    results = await store.search_by_text(query, top_k=top_k)
    return [
        {"trace": trace.to_dict(), "similarity": float(score)}
        for trace, score in results
    ]


@router.get("/results")
async def list_results():
    """List saved ablation experiment result files."""
    from pathlib import Path
    results_path = Path("./results")
    if not results_path.exists():
        return []
    files = sorted(results_path.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [{"filename": f.name, "size": f.stat().st_size} for f in files[:20]]


@router.get("/results/{filename}")
async def get_result_file(filename: str):
    """Read a specific result file."""
    import json
    from pathlib import Path
    root = Path("./results").resolve()
    path = (root / filename).resolve()
    if path.parent != root or path.suffix != ".json" or not path.is_file():
        return {"error": "not found"}
    return json.loads(path.read_text(encoding="utf-8"))
