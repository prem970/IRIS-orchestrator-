"""Regression tests for runtime and evaluation-validity bugs. No network calls."""
from __future__ import annotations

import os

import pytest

from iris.core.orchestration import StoppingMode, TopologyConfig
from iris.core.policy import PolicyConfig
from iris.memory.store import ExperienceStore
from iris.models.base import AbstractLLMProvider, LLMResponse
from iris.orchestrator import IRISOrchestrator
from iris.topology.graph import AgentGraph
from iris.verification.engine import (
    VerificationEngine,
    extract_example_tests,
    extract_final_number,
    run_python,
)


class ScriptedLLM(AbstractLLMProvider):
    """Replies via a function of the prompt and records every prompt."""

    provider_name = "scripted"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def model_name(self) -> str:
        return "scripted"

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return 0.0

    async def complete(self, prompt, max_tokens=1024, temperature=0.7, stop=None):
        self.prompts.append(prompt)
        return LLMResponse(content=self.reply(prompt), tokens_used=15,
                           prompt_tokens=11, completion_tokens=4)

    def get_provider(self, tier):  # doubles as the router
        return self


def make(llm, **config) -> IRISOrchestrator:
    config.setdefault("max_agents", 3)
    return IRISOrchestrator(
        model_router=llm,
        experience_store=ExperienceStore(use_vector_db=False, persist_to_disk=False),
        policy_config=PolicyConfig(use_experience=False, stopping_mode=StoppingMode.CONFIDENCE, **config),
    )


def role_of(prompt: str) -> str:
    return prompt.split("You are the ")[1].split(" agent")[0] if "You are the " in prompt else "judge"


CODE_TASK = '''Complete the function.
```python
def add(a, b):
    """Add two numbers.
    >>> add(2, 3)
    5
    """
```'''
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
BAD = "```python\ndef add(a, b):\n    return a - b\n```"


def test_topology_edges_match_agent_ids():
    graph = AgentGraph.from_config(TopologyConfig(edges=[("planner", "coder")]),
                                   ["agent_planner", "agent_coder"])
    assert graph.can_communicate("agent_planner", "agent_coder")


@pytest.mark.asyncio
async def test_team_agents_read_earlier_outputs_and_reviewer_is_not_the_answer():
    replies = {"planner": "PLAN-NOTE", "coder": GOOD, "verifier": "APPROVE"}
    llm = ScriptedLLM(lambda p: replies[role_of(p)])
    res = await make(llm, execution_mode="team").run(CODE_TASK, task_type="code", split="test")
    assert res["answer"] == GOOD
    coder_prompt = next(p for p in llm.prompts if role_of(p) == "coder")
    assert "PLAN-NOTE" in coder_prompt
    assert res["communication"]["total_messages"] > 0


@pytest.mark.asyncio
async def test_cascade_uses_one_call_when_visible_examples_pass():
    llm = ScriptedLLM(lambda p: GOOD)
    res = await make(llm).run(CODE_TASK, task_type="code", split="test")
    assert (res["llm_calls"], res["escalated"], res["verification"]["passed"]) == (1, False, True)
    assert res["metrics"].total_tokens == 15  # measured, not estimated from word counts
    assert res["metrics"].agents_used == 1


@pytest.mark.asyncio
async def test_cascade_escalates_when_examples_fail():
    llm = ScriptedLLM(lambda p: GOOD if "rejected because" in p else
                      {"planner": "plan", "coder": BAD, "verifier": "APPROVE"}[role_of(p)])
    res = await make(llm).run(CODE_TASK, task_type="code", split="test")
    assert res["escalated"] and res["verification"]["recovered"] and res["answer"] == GOOD
    assert res["original_answer"] == BAD


@pytest.mark.asyncio
async def test_reviewer_cannot_replace_code_that_passes_visible_examples():
    llm = ScriptedLLM(lambda p: {"planner": "plan", "coder": GOOD, "verifier": BAD}[role_of(p)])
    res = await make(llm, execution_mode="team").run(CODE_TASK, task_type="code", split="test")
    assert res["answer"] == GOOD


@pytest.mark.asyncio
async def test_ground_truth_never_steers_the_run():
    """A wrong but self-consistent answer must be accepted and then scored as wrong."""
    llm = ScriptedLLM(lambda p: "FINAL_ANSWER: 7")
    calls = []

    def oracle(answer: str) -> bool:
        calls.append(answer)
        return False

    res = await make(llm).run("What is 2+3?", task_type="math", split="test", correctness_oracle=oracle)
    assert len(calls) == 1
    assert res["verification"]["passed"] is True
    assert res["ground_truth_correct"] is False
    assert res["escalated"] is False


@pytest.mark.asyncio
async def test_math_disagreement_is_settled_by_majority():
    answers = iter(["FINAL_ANSWER: 5", "FINAL_ANSWER: 6"])
    llm = ScriptedLLM(lambda p: next(answers, "FINAL_ANSWER: 5"))
    res = await make(llm).run("What is 2+3?", task_type="math", split="test")
    assert res["verification"]["passed"] and extract_final_number(res["answer"]) == 5
    assert res["escalated"]


@pytest.mark.asyncio
async def test_failed_model_calls_never_become_the_answer():
    def boom(prompt):
        raise RuntimeError("offline")

    res = await make(ScriptedLLM(boom)).run("What is 2+3?", task_type="math", split="test")
    assert res["answer"] == "" and res["success"] is False and res["errors"]


def test_example_extraction_uses_only_the_task_text():
    assert "add(2, 3)" in extract_example_tests(CODE_TASK)
    arrow = 'def sq(lst):\n    """\n    sq([1,2,3]) => 14\n    """'
    assert "sq([1,2,3])" in extract_example_tests(arrow)
    assert extract_example_tests("Write a function add(a, b).") is None
    unquoted = 'def happy(s):\n    """\n    happy(abc) => True\n    """'
    assert extract_example_tests(unquoted) is None


def test_final_number_prefers_the_committed_answer():
    assert extract_final_number("FINAL_ANSWER: 1,200 (checked 3 times)") == 1200
    assert extract_final_number("so \\boxed{42}. Step 2 done") == 42


def test_verdict_parsing_and_confident_fail():
    v = VerificationEngine._parse_verdict("PASS, confidence 0.9. No failures found.", "llm_judge")
    assert v.passed and v.confidence == 0.9
    assert not VerificationEngine._parse_verdict("FAIL (confidence: 1.0)", "llm_judge").passed


def test_generated_code_does_not_see_api_keys(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "secret-value")
    res = run_python("import os; print(os.environ.get('NVIDIA_API_KEY'))")
    assert res.stdout.strip() == "None"


def test_e15_summary_pairs_tasks_and_drops_errored_ones():
    from iris.experiments.e15_live_comparison import summarize

    def row(system, task, ok, error=""):
        return {"system": system, "task_id": task, "gt_correct": ok, "total_tokens": 10,
                "latency_s": 1.0, "cost_usd": 0.0, "escalated": 0, "error": error}

    out = summarize([row("single", "a", 0), row("iris_cascade", "a", 1),
                     row("single", "b", 1), row("iris_cascade", "b", 0, "timeout")])
    assert out["n_paired_tasks"] == 1 and out["n_rows_with_errors"] == 1
    assert out["systems"]["iris_cascade"]["vs_single"]["only_this_correct"] == 1


def test_code_runner_does_not_inherit_stdin(monkeypatch):
    import subprocess

    from iris.verification import engine

    seen = {}
    monkeypatch.setattr(engine.subprocess, "run", lambda *a, **k: seen.update(k))
    engine.run_python("print(1)")
    assert seen["stdin"] is subprocess.DEVNULL
