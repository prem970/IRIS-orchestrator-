"""
IRIS — Reflection Engine
After each task, analyzes the orchestration trace and extracts lessons
to improve future orchestration decisions.
"""
from __future__ import annotations
import logging
from iris.memory.trace import OrchestrationTrace
from iris.models.base import AbstractLLMProvider

logger = logging.getLogger(__name__)

REFLECTION_PROMPT = """You are the IRIS orchestration reflection engine.
Analyze this orchestration trace and extract lessons for future tasks.

Task: {task}
Agents used: {agents}
Success: {success}
Quality score: {quality}
Tokens used: {tokens}
Messages sent: {messages}
Composite score: {composite}

Please provide:
1. What worked well in this orchestration strategy
2. What could be improved
3. 2-3 specific lessons for similar future tasks
4. Recommended agent composition for similar tasks
Be concise and actionable."""


class ReflectionEngine:
    """
    Generates post-task reflections and lesson extraction.
    Used to distill orchestration experience into reusable patterns.
    """

    def __init__(self, llm: AbstractLLMProvider | None = None):
        self._llm = llm

    async def reflect(self, trace: OrchestrationTrace) -> OrchestrationTrace:
        """Analyze a trace and populate its reflection field with lessons."""
        if self._llm is None:
            trace.reflection = self._heuristic_reflection(trace)
            trace.lessons_learned = self._extract_heuristic_lessons(trace)
            return trace

        prompt = REFLECTION_PROMPT.format(
            task=trace.task_description[:300],
            agents=trace.agents_used,
            success=trace.success,
            quality=f"{trace.quality_score:.2f}",
            tokens=trace.total_tokens,
            messages=trace.total_messages,
            composite=f"{trace.composite_score:.3f}",
        )
        try:
            resp = await self._llm.complete(prompt, max_tokens=600)
            trace.reflection = resp.content
            trace.lessons_learned = self._parse_lessons(resp.content)
        except Exception as exc:
            logger.warning("LLM reflection failed: %s", exc)
            trace.reflection = self._heuristic_reflection(trace)
            trace.lessons_learned = self._extract_heuristic_lessons(trace)
        return trace

    def _heuristic_reflection(self, trace: OrchestrationTrace) -> str:
        lines = [f"Task type: {trace.task_type}"]
        if trace.success:
            lines.append(f"✓ Task succeeded with composite score {trace.composite_score:.3f}")
        else:
            lines.append("✗ Task failed — consider adjusting agent composition or verification")
        if trace.total_tokens > 30_000:
            lines.append("Token usage was high — consider using faster models for simple subtasks")
        if trace.total_messages > 30:
            lines.append("Communication overhead was high — tighten message filtering")
        if trace.recovery_attempts > 0:
            lines.append(f"Recovery was needed ({trace.recovery_attempts} attempts)")
        return "\n".join(lines)

    def _extract_heuristic_lessons(self, trace: OrchestrationTrace) -> list[str]:
        lessons = []
        if trace.success and trace.composite_score > 0.75:
            lessons.append(f"Agents {trace.agents_used} worked well for {trace.task_type} tasks")
        if trace.total_tokens < 10_000 and trace.success:
            lessons.append("Task was efficiently solved — this configuration is token-efficient")
        if not trace.success:
            lessons.append("For failed tasks of this type, add a critic agent for error checking")
        return lessons

    def _parse_lessons(self, text: str) -> list[str]:
        """Extract bullet points from reflection text as lessons."""
        import re
        lines = text.split("\n")
        lessons = [
            re.sub(r"^[\d\.\-\*\•]+\s*", "", line).strip()
            for line in lines
            if line.strip() and re.match(r"^[\d\.\-\*\•]", line.strip())
        ]
        return lessons[:5]
