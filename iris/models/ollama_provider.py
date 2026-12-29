"""
IRIS — Ollama Provider (Local & Cloud Endpoint Support)
Supports local Ollama servers as well as cloud-hosted Ollama / OpenAI-compatible endpoints.
"""
from __future__ import annotations

import logging
import os
import time
import httpx

from iris.models.base import AbstractLLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class OllamaProvider(AbstractLLMProvider):
    """
    Ollama LLM backend (Local or Cloud).
    Default base URL: http://localhost:11434
    Supports custom base URLs and Bearer API keys.
    """
    provider_name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ):
        self._model = model or os.getenv("OLLAMA_DEFAULT_MODEL", "nemotron-3-super")
        self._base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self._api_key = api_key or os.getenv("OLLAMA_API_KEY", "")
        self._timeout = timeout

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        self._client = httpx.AsyncClient(base_url=self._base_url, headers=headers, timeout=timeout)

    def model_name(self) -> str:
        return self._model

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return 0.0

    async def complete(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        t0 = time.time()

        # 1. Try standard Ollama native API: /api/generate
        payload_native = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if stop:
            payload_native["options"]["stop"] = stop

        try:
            resp = await self._client.post("/api/generate", json=payload_native)

            # If /api/generate exists (200 OK)
            if resp.status_code == 200:
                data = resp.json()
                content = data.get("response", "")
                prompt_tokens = data.get("prompt_eval_count", len(prompt.split()) * 4 // 3)
                completion_tokens = data.get("eval_count", len(content.split()) * 4 // 3)
                return LLMResponse(
                    content=content,
                    tokens_used=prompt_tokens + completion_tokens,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=self._model,
                    provider=self.provider_name,
                    latency_seconds=time.time() - t0,
                )

            # 2. If 404, try OpenAI-compatible endpoint format: /v1/chat/completions (used by cloud proxies)
            if resp.status_code in (404, 405):
                payload_v1 = {
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if stop:
                    payload_v1["stop"] = stop

                resp_v1 = await self._client.post("/v1/chat/completions", json=payload_v1)
                if resp_v1.status_code == 200:
                    data = resp_v1.json()
                    choice = data.get("choices", [{}])[0]
                    content = choice.get("message", {}).get("content", "")
                    usage = data.get("usage", {})
                    pt = usage.get("prompt_tokens", len(prompt.split()) * 4 // 3)
                    ct = usage.get("completion_tokens", len(content.split()) * 4 // 3)
                    return LLMResponse(
                        content=content,
                        tokens_used=pt + ct,
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        model=self._model,
                        provider=self.provider_name,
                        latency_seconds=time.time() - t0,
                    )

            resp.raise_for_status()

        except httpx.ConnectError:
            logger.warning("Ollama not connected at %s", self._base_url)
            raise RuntimeError(
                f"Ollama server not reachable at '{self._base_url}'. "
                "If running locally, start `ollama serve`. "
                "If using a cloud provider, update OLLAMA_BASE_URL in your .env file."
            )
        except Exception as exc:
            logger.error("Ollama completion error: %s", exc)
            raise

        return LLMResponse(
            content=f"[Ollama Response from {self._model}]",
            tokens_used=100,
            latency_seconds=time.time() - t0,
        )

    async def list_models(self) -> list[str]:
        try:
            resp = await self._client.get("/api/tags")
            if resp.status_code == 200:
                return [m["name"] for m in resp.json().get("models", [])]
        except Exception:
            pass
        return []

    async def close(self) -> None:
        await self._client.aclose()
