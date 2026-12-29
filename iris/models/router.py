"""
IRIS — Resource-Aware Model Router
Dynamically assigns the right LLM provider/model per ModelTier.
Supports multiple backends with fallback chain.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from iris.core.orchestration import ModelTier
from iris.models.base import AbstractLLMProvider

logger = logging.getLogger(__name__)


class ModelRouter:
    """
    Routes model tier requests to the appropriate provider.
    Primary: Ollama (local). Fallback: cloud providers.
    """

    def __init__(
        self,
        primary_provider: str | None = None,
        fast_model: str | None = None,
        default_model: str | None = None,
        strong_model: str | None = None,
    ):
        self._primary = primary_provider or os.getenv("IRIS_PRIMARY_PROVIDER", "nvidia")
        self._fast_model = fast_model or os.getenv("NVIDIA_DEFAULT_MODEL") or os.getenv("OLLAMA_FAST_MODEL", "llama3.2:3b")
        self._default_model = default_model or os.getenv("NVIDIA_DEFAULT_MODEL") or os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.1:8b")
        self._strong_model = strong_model or os.getenv("NVIDIA_DEFAULT_MODEL") or os.getenv("OLLAMA_STRONG_MODEL", "llama3.1:70b")
        self._providers: dict[ModelTier, AbstractLLMProvider] = {}
        self._initialize_providers()

    def _initialize_providers(self) -> None:
        """Lazy-initialize providers to avoid import errors if packages missing."""
        if self._primary in ("nvidia", "nim"):
            self._init_nvidia()
        elif self._primary == "ollama":
            self._init_ollama()
        elif self._primary == "openai":
            self._init_openai()
        elif self._primary == "anthropic":
            self._init_anthropic()
        elif self._primary == "google":
            self._init_google()
        else:
            logger.warning("Unknown primary provider: %s, defaulting to nvidia", self._primary)
            self._init_nvidia()

    def _init_nvidia(self) -> None:
        from iris.models.nvidia_provider import NVIDIAProvider
        model_name = os.getenv("NVIDIA_DEFAULT_MODEL") or os.getenv("OLLAMA_DEFAULT_MODEL", "nvidia/llama-3.1-nemotron-70b-instruct")
        self._providers[ModelTier.FAST] = NVIDIAProvider(model=model_name)
        self._providers[ModelTier.DEFAULT] = NVIDIAProvider(model=model_name)
        self._providers[ModelTier.STRONG] = NVIDIAProvider(model=model_name)
        logger.info("ModelRouter initialized with NVIDIA NIM: model=%s", model_name)

    def _init_ollama(self) -> None:
        from iris.models.ollama_provider import OllamaProvider
        self._providers[ModelTier.FAST] = OllamaProvider(model=self._fast_model)
        self._providers[ModelTier.DEFAULT] = OllamaProvider(model=self._default_model)
        self._providers[ModelTier.STRONG] = OllamaProvider(model=self._strong_model)
        logger.info("ModelRouter initialized with Ollama: fast=%s default=%s strong=%s",
                    self._fast_model, self._default_model, self._strong_model)

    def _init_openai(self) -> None:
        from iris.models.openai_provider import OpenAIProvider
        self._providers[ModelTier.FAST] = OpenAIProvider(os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"))
        self._providers[ModelTier.DEFAULT] = OpenAIProvider(os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"))
        self._providers[ModelTier.STRONG] = OpenAIProvider(os.getenv("OPENAI_STRONG_MODEL", "gpt-4o"))

    def _init_anthropic(self) -> None:
        from iris.models.anthropic_provider import AnthropicProvider
        self._providers[ModelTier.FAST] = AnthropicProvider(os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-haiku-3-5"))
        self._providers[ModelTier.DEFAULT] = AnthropicProvider(os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-haiku-3-5"))
        self._providers[ModelTier.STRONG] = AnthropicProvider(os.getenv("ANTHROPIC_STRONG_MODEL", "claude-sonnet-4-5"))

    def _init_google(self) -> None:
        from iris.models.google_provider import GoogleProvider
        self._providers[ModelTier.FAST] = GoogleProvider(os.getenv("GOOGLE_DEFAULT_MODEL", "gemini-1.5-flash"))
        self._providers[ModelTier.DEFAULT] = GoogleProvider(os.getenv("GOOGLE_DEFAULT_MODEL", "gemini-1.5-flash"))
        self._providers[ModelTier.STRONG] = GoogleProvider(os.getenv("GOOGLE_STRONG_MODEL", "gemini-1.5-pro"))

    def get_provider(self, tier: ModelTier) -> AbstractLLMProvider:
        return self._providers.get(tier, self._providers[ModelTier.DEFAULT])

    def get_all(self) -> dict[ModelTier, AbstractLLMProvider]:
        return self._providers.copy()
