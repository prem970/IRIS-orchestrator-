"""IRIS — OpenAI Provider"""
from __future__ import annotations
import os, time, logging
from iris.models.base import AbstractLLMProvider, LLMResponse

logger = logging.getLogger(__name__)

PRICING = {
    "gpt-4o": (2.5e-6, 10e-6),
    "gpt-4o-mini": (0.15e-6, 0.6e-6),
    "gpt-3.5-turbo": (0.5e-6, 1.5e-6),
}


class OpenAIProvider(AbstractLLMProvider):
    provider_name = "openai"

    def __init__(self, model: str | None = None):
        self._model = model or os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini")
        self._api_key = os.getenv("OPENAI_API_KEY", "")

    def model_name(self) -> str:
        return self._model

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_p, out_p = PRICING.get(self._model, (1e-6, 3e-6))
        return prompt_tokens * in_p + completion_tokens * out_p

    async def complete(self, prompt: str, max_tokens: int = 1024,
                       temperature: float = 0.7, stop: list[str] | None = None) -> LLMResponse:
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        t0 = time.time()
        try:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=self._api_key)
            resp = await client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
            content = resp.choices[0].message.content or ""
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
            return LLMResponse(content=content, tokens_used=pt + ct, prompt_tokens=pt,
                               completion_tokens=ct, model=self._model, provider=self.provider_name,
                               cost_usd=self.estimate_cost(pt, ct), latency_seconds=time.time() - t0)
        except Exception as exc:
            logger.error("OpenAI error: %s", exc)
            raise
