"""IRIS — Google Gemini Provider"""
from __future__ import annotations
import os, time, logging
from iris.models.base import AbstractLLMProvider, LLMResponse
logger = logging.getLogger(__name__)

class GoogleProvider(AbstractLLMProvider):
    provider_name = "google"
    def __init__(self, model: str | None = None):
        self._model = model or os.getenv("GOOGLE_DEFAULT_MODEL", "gemini-1.5-flash")
        self._api_key = os.getenv("GOOGLE_API_KEY", "")
    def model_name(self) -> str: return self._model
    def estimate_cost(self, pt: int, ct: int) -> float:
        costs = {"gemini-1.5-flash": (0.075e-6, 0.3e-6), "gemini-1.5-pro": (1.25e-6, 5e-6)}
        ip, op = costs.get(self._model, (0.5e-6, 1.5e-6))
        return pt * ip + ct * op
    async def complete(self, prompt: str, max_tokens: int = 1024,
                       temperature: float = 0.7, stop: list[str] | None = None) -> LLMResponse:
        if not self._api_key: raise RuntimeError("GOOGLE_API_KEY not set")
        t0 = time.time()
        try:
            import google.generativeai as genai
            genai.configure(api_key=self._api_key)
            model = genai.GenerativeModel(self._model)
            resp = await model.generate_content_async(
                prompt,
                generation_config={"max_output_tokens": max_tokens, "temperature": temperature})
            content = resp.text or ""
            pt = resp.usage_metadata.prompt_token_count if hasattr(resp, "usage_metadata") else 0
            ct = resp.usage_metadata.candidates_token_count if hasattr(resp, "usage_metadata") else 0
            return LLMResponse(content=content, tokens_used=pt+ct, prompt_tokens=pt,
                               completion_tokens=ct, model=self._model, provider=self.provider_name,
                               cost_usd=self.estimate_cost(pt,ct), latency_seconds=time.time()-t0)
        except Exception as exc:
            logger.error("Google error: %s", exc); raise
