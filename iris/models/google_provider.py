"""IRIS — Google Gemini Provider (REST API, supports Gemini 3.5+)"""
from __future__ import annotations

import asyncio
import logging
import os
import time

import httpx

from iris.models.base import AbstractLLMProvider, LLMResponse

logger = logging.getLogger(__name__)

# Serialize requests to respect free-tier RPM limits cleanly
_REQUEST_LOCK = asyncio.Lock()
_LAST_CALL_TS = 0.0
_MIN_INTERVAL_S = float(os.getenv("GOOGLE_MIN_INTERVAL_S", "0.8"))


class GoogleProvider(AbstractLLMProvider):
    provider_name = "google"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 60.0):
        self._model = model or os.getenv("GOOGLE_DEFAULT_MODEL", "gemini-4-helium")
        self._api_key = api_key or os.getenv("GOOGLE_API_KEY", "")
        self._timeout = timeout

    def model_name(self) -> str:
        return self._model

    def estimate_cost(self, pt: int, ct: int) -> float:
        costs = {
            "gemini-3.5-flash-lite": (0.10e-6, 0.40e-6),
            "gemini-2.5-flash": (0.15e-6, 0.60e-6),
            "gemini-1.5-flash": (0.075e-6, 0.30e-6),
            "gemini-1.5-pro": (1.25e-6, 5.00e-6),
        }
        ip, op = costs.get(self._model, (0.10e-6, 0.40e-6))
        return pt * ip + ct * op

    async def complete(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        if not self._api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        t0 = time.time()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        gen_cfg: dict = {"maxOutputTokens": max_tokens, "temperature": temperature}
        if stop:
            gen_cfg["stopSequences"] = stop
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        try:
            global _LAST_CALL_TS
            data: dict = {}
            async with _REQUEST_LOCK:
                wait = _MIN_INTERVAL_S - (time.time() - _LAST_CALL_TS)
                if wait > 0:
                    await asyncio.sleep(wait)
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    for attempt in range(4):
                        resp = await client.post(url, headers=headers, json=payload)
                        _LAST_CALL_TS = time.time()
                        if resp.status_code in (429, 503) and attempt < 3:
                            await asyncio.sleep(2.5 * (attempt + 1))
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        break
            candidates = data.get("candidates", [])
            content = ""
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                content = "".join(p.get("text", "") for p in parts if "text" in p)
            usage = data.get("usageMetadata", {})
            pt = int(usage.get("promptTokenCount", len(prompt.split()) * 4 // 3))
            ct = int(usage.get("candidatesTokenCount", len(content.split()) * 4 // 3))
            return LLMResponse(
                content=content,
                tokens_used=pt + ct,
                prompt_tokens=pt,
                completion_tokens=ct,
                model=self._model,
                provider=self.provider_name,
                cost_usd=self.estimate_cost(pt, ct),
                latency_seconds=time.time() - t0,
            )
        except httpx.HTTPStatusError as exc:
            logger.error("Google Gemini HTTP error: status=%s model=%s", exc.response.status_code, self._model)
            raise RuntimeError(f"Google Gemini HTTP {exc.response.status_code} for model {self._model}") from None
        except Exception as exc:
            logger.error("Google Gemini error: %s", type(exc).__name__)
            raise
