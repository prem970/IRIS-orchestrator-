"""
IRIS — NVIDIA NIM Provider
Connects to NVIDIA NIM / NVIDIA Build Cloud API endpoints (https://integrate.api.nvidia.com/v1).
"""
import asyncio
import logging
import os
import random
import time
import httpx

from iris.models.base import AbstractLLMProvider, LLMResponse

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

# Global semaphore across instances to respect NVIDIA NIM rate limits (default: 10 concurrent requests)
_NVIDIA_SEMAPHORE: asyncio.Semaphore | None = None

def _get_nvidia_semaphore() -> asyncio.Semaphore:
    global _NVIDIA_SEMAPHORE
    if _NVIDIA_SEMAPHORE is None:
        concurrency = int(os.getenv("NVIDIA_CONCURRENCY", "10"))
        _NVIDIA_SEMAPHORE = asyncio.Semaphore(concurrency)
    return _NVIDIA_SEMAPHORE


class NVIDIAProvider(AbstractLLMProvider):
    """
    NVIDIA NIM Cloud LLM backend.
    Default endpoint: https://integrate.api.nvidia.com/v1
    Default model: nvidia/llama-3.1-nemotron-70b-instruct or nemotron-3-super
    """
    provider_name = "nvidia"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 180.0,
    ):
        self._model = model or os.getenv("NVIDIA_DEFAULT_MODEL") or os.getenv("OLLAMA_DEFAULT_MODEL", "nvidia/llama-3.1-nemotron-70b-instruct")
        self._base_url = (
            base_url or os.getenv("NVIDIA_BASE_URL") or os.getenv("OLLAMA_BASE_URL", "https://integrate.api.nvidia.com/v1")
        ).rstrip("/") + "/"
        self._api_key = api_key or os.getenv("NVIDIA_API_KEY") or os.getenv("OLLAMA_API_KEY", "")
        self._timeout = timeout

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        timeout_config = httpx.Timeout(timeout, connect=30.0, read=timeout, write=60.0)
        limits = httpx.Limits(max_keepalive_connections=20, max_connections=50)
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout_config,
            limits=limits,
        )

    def model_name(self) -> str:
        return self._model

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return 0.0  # Included in NVIDIA NIM API credits

    async def complete(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        t0 = time.time()

        if not self._api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY (or OLLAMA_API_KEY) is not set in your .env file."
            )

        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop:
            payload["stop"] = stop

        max_retries = 4
        for attempt in range(max_retries + 1):
            try:
                async with _get_nvidia_semaphore():
                    resp = await self._client.post("chat/completions", json=payload)
                    if resp.status_code == 429:
                        wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                        logger.warning("NVIDIA NIM 429 Rate Limit (attempt %d/%d). Sleeping %.1fs...", attempt + 1, max_retries, wait_time)
                        await asyncio.sleep(wait_time)
                        continue
                    elif resp.status_code != 200:
                        logger.error("NVIDIA NIM Error (%d): %s", resp.status_code, resp.text[:300])
                        resp.raise_for_status()

                    data = resp.json()
                    choice = data.get("choices", [{}])[0]
                    content = choice.get("message", {}).get("content") or ""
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
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                permanent = status is not None and 400 <= status < 500  # bad key, retired model
                if attempt < max_retries and not permanent:
                    wait_time = (2 ** attempt) + random.uniform(1.0, 2.0)
                    logger.warning("NVIDIA NIM attempt %d failed (%s); retrying in %.1fs...", attempt + 1, exc, wait_time)
                    await asyncio.sleep(wait_time)
                    continue
                logger.error("NVIDIA completion error after retries: %s", exc)
                raise
            except Exception as exc:
                logger.error("NVIDIA completion error: %s", exc)
                raise

        raise RuntimeError(f"NVIDIA NIM still rate limited after {max_retries + 1} attempts")

    async def close(self) -> None:
        await self._client.aclose()

