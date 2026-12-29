"""
IRIS — Experience Store
Persists orchestration traces using ChromaDB with semantic embeddings.
Falls back cleanly to fast feature-vector + JSON store when ChromaDB is
unavailable or disabled (e.g., deterministic offline experiments & tests).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from iris.memory.trace import OrchestrationTrace

logger = logging.getLogger(__name__)


class ExperienceStore:
    """
    Dual-backend experience store:
    1. ChromaDB for semantic similarity search (optional, lazy-loaded)
    2. JSON file + numpy vector index for fast, deterministic persistence
    """

    def __init__(
        self,
        store_path: str = "./data/experience_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        max_traces: int = 10_000,
        use_vector_db: bool = True,
        persist_to_disk: bool = True,
    ):
        self._path = Path(store_path)
        self._persist_to_disk = persist_to_disk
        if persist_to_disk:
            self._path.mkdir(parents=True, exist_ok=True)
        self._json_path = self._path / "traces.json"
        self._max_traces = max_traces
        self._embedding_model_name = embedding_model
        self._use_vector_db = use_vector_db

        # In-memory trace cache
        self._traces: dict[str, OrchestrationTrace] = {}
        self._embedding_model = None
        self._chroma_collection = None
        self._vector_store_initialized = False

        if persist_to_disk:
            self._load_json_store()

    # ── Init ─────────────────────────────────────────────────────────────────

    def _ensure_vector_store(self) -> None:
        """Lazy-initialize ChromaDB + SentenceTransformers on first use."""
        if not self._use_vector_db or self._vector_store_initialized:
            return
        self._vector_store_initialized = True
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(self._embedding_model_name)
            client = chromadb.PersistentClient(path=str(self._path / "chroma"))
            self._chroma_collection = client.get_or_create_collection(
                name="iris_experiences",
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB experience store initialized at %s", self._path)
        except Exception as exc:
            logger.warning("ChromaDB init skipped/failed: %s; using JSON-only store", exc)

    def _load_json_store(self) -> None:
        if self._json_path.exists():
            try:
                data = json.loads(self._json_path.read_text(encoding="utf-8"))
                valid_fields = set(OrchestrationTrace.__dataclass_fields__.keys())
                for d in data:
                    trace = OrchestrationTrace(**{
                        k: v for k, v in d.items() if k in valid_fields
                    })
                    self._traces[trace.trace_id] = trace
                logger.info("Loaded %d traces from JSON store", len(self._traces))
            except Exception as exc:
                logger.warning("Failed to load JSON store: %s", exc)

    # ── Public API ────────────────────────────────────────────────────────────

    async def add(self, trace: OrchestrationTrace) -> None:
        """Store a new orchestration trace."""
        self._traces[trace.trace_id] = trace

        if self._use_vector_db:
            self._ensure_vector_store()
            if self._chroma_collection and self._embedding_model:
                try:
                    emb = self._embedding_model.encode(trace.task_description)
                    embedding = emb.tolist() if hasattr(emb, "tolist") else list(emb)
                    self._chroma_collection.add(
                        ids=[trace.trace_id],
                        embeddings=[embedding],
                        documents=[trace.task_description[:500]],
                        metadatas=[{
                            "task_type": trace.task_type,
                            "split": trace.split,
                            "success": str(trace.success),
                            "composite_score": float(trace.composite_score),
                            "variant": trace.variant,
                        }],
                    )
                except Exception as exc:
                    logger.warning("ChromaDB add failed: %s", exc)

        # Evict oldest if over limit
        if len(self._traces) > self._max_traces:
            oldest = min(self._traces.values(), key=lambda t: t.created_at)
            del self._traces[oldest.trace_id]

        if self._persist_to_disk:
            self._save_json_store()

    async def get_all(self) -> list[OrchestrationTrace]:
        return list(self._traces.values())

    async def get(self, trace_id: str) -> OrchestrationTrace | None:
        return self._traces.get(trace_id)

    async def search_by_text(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[OrchestrationTrace, float]]:
        """Semantic text search using ChromaDB or token-overlap fallback."""
        if self._use_vector_db:
            self._ensure_vector_store()
            if self._chroma_collection and self._embedding_model:
                try:
                    emb = self._embedding_model.encode(query)
                    embedding = emb.tolist() if hasattr(emb, "tolist") else list(emb)
                    results = self._chroma_collection.query(
                        query_embeddings=[embedding],
                        n_results=min(top_k, len(self._traces)),
                    )
                    out = []
                    for i, trace_id in enumerate(results["ids"][0]):
                        trace = self._traces.get(trace_id)
                        if trace:
                            dist = results["distances"][0][i] if results.get("distances") else 0.0
                            similarity = 1.0 - dist
                            out.append((trace, similarity))
                    return out
                except Exception as exc:
                    logger.warning("ChromaDB search failed: %s", exc)

        # Fallback: Jaccard token similarity
        q_tokens = set(query.lower().split())
        scored: list[tuple[OrchestrationTrace, float]] = []
        for t in self._traces.values():
            t_tokens = set(t.task_description.lower().split())
            union = max(len(q_tokens | t_tokens), 1)
            sim = len(q_tokens & t_tokens) / union
            scored.append((t, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    async def search_by_vector(
        self,
        feature_vector: list[float],
        top_k: int = 5,
        exclude_task_ids: set[str] | None = None,
        allowed_splits: set[str] | None = None,
        before_timestamp: float | None = None,
    ) -> list[tuple[OrchestrationTrace, float]]:
        """
        Cosine similarity search using stored task feature vectors.
        Enforces leakage prevention via exclude_task_ids, allowed_splits,
        and before_timestamp (excludes future observations).
        """
        if not self._traces:
            return []

        exclude = exclude_task_ids or set()
        query_vec = np.array(feature_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        scored: list[tuple[OrchestrationTrace, float]] = []

        for trace in self._traces.values():
            if trace.task_id in exclude:
                continue
            if allowed_splits is not None and trace.split not in allowed_splits:
                continue
            if before_timestamp is not None and trace.created_at >= before_timestamp:
                continue
            if not trace.task_features_vector:
                continue
            stored_vec = np.array(trace.task_features_vector, dtype=np.float32)
            if query_vec.shape != stored_vec.shape:
                continue
            norm = q_norm * float(np.linalg.norm(stored_vec))
            sim = float(np.dot(query_vec, stored_vec) / max(norm, 1e-9))
            scored.append((trace, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, Any]:
        traces = list(self._traces.values())
        if not traces:
            return {"total_traces": 0}
        return {
            "total_traces": len(traces),
            "success_rate": sum(t.success for t in traces) / len(traces),
            "avg_composite_score": sum(t.composite_score for t in traces) / len(traces),
            "avg_tokens": sum(t.total_tokens for t in traces) / len(traces),
            "task_types": list({t.task_type for t in traces}),
            "splits": list({t.split for t in traces}),
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_json_store(self) -> None:
        try:
            data = [
                t.to_dict() if hasattr(t, "to_dict") else t
                for t in self._traces.values()
            ]
            self._json_path.write_text(
                json.dumps(data, indent=2, default=str), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("JSON store save failed: %s", exc)
