"""IRIS — Anthropic Provider"""
from __future__ import annotations
import os, time, logging
from iris.models.base import AbstractLLMProvider, LLMResponse
logger = logging.getLogger(__name__)

PRICING = {
    "claude-haiku-3-5": (0.8e-6, 4e-6),
    "claude-sonnet-4-5": (3e-6, 15e-6),
    "claude-opus-4": (15e-6, 75e-6),
}

class AnthropicProvider(AbstractLLMProvider):
    provider_name = "anthropic"
    def __init__(self, model: str | None = None):
        self._model = model or os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-haiku-3-5")
        self._api_key = os.getenv("ANTHROPIC_API_KEY", "")
    def model_name(self) -> str: return self._model
    def estimate_cost(self, pt: int, ct: int) -> float:
        ip, op = PRICING.get(self._model, (3e-6, 15e-6))
        return pt * ip + ct * op
    async def complete(self, prompt: str, max_tokens: int = 1024,
                       temperature: float = 0.7, stop: list[str] | None = None) -> LLMResponse:
        if not self._api_key: raise RuntimeError("ANTHROPIC_API_KEY not set")
        t0 = time.time()
        try:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=self._api_key)
            resp = await client.messages.create(
                model=self._model, max_tokens=max_tokens, temperature=temperature,
                messages=[{"role": "user", "content": prompt}])
            content = resp.content[0].text if resp.content else ""
            pt = resp.usage.input_tokens; ct = resp.usage.output_tokens
            return LLMResponse(content=content, tokens_used=pt+ct, prompt_tokens=pt,
                               completion_tokens=ct, model=self._model, provider=self.provider_name,
                               cost_usd=self.estimate_cost(pt,ct), latency_seconds=time.time()-t0)
        except Exception as exc:
            logger.error("Anthropic error: %s", exc); raise
