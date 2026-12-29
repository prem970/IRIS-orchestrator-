"""
IRIS — Extended IRIS-Specific Benchmark & Calibrated Simulation Environment

NOTE: This is an IRIS-specific synthetic benchmark designed to isolate orchestration
policy quality from stochastic worker-LLM noise (following the OrchBench principle).
It is NOT a third-party benchmark (GSM8K / HumanEval / GAIA) and simulation outputs
must NOT be presented as live LLM executions.

Updates:
  - Expanded to 160 tasks: train=56, val=24, test=48, ood_test=32
  - Genuinely held-out OOD task families (security_audit, bioinformatics,
    financial_risk, distributed_consensus) never seen in train/val/test
  - Rich task metadata (family, rubric, source, duplicate_group)
  - Automated cross-split near-duplicate checker
  - Independent ground_truth_correct vs verification_passed simulation for E11
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from iris.core.cost_accounting import DEFAULT_TIER_PRICING_PER_1K
from iris.core.objectives import MultiObjectiveScorer, TaskMetrics
from iris.core.orchestration import (
    CommunicationMode,
    ModelTier,
    OrchestrationAction,
    StoppingMode,
    TopologyType,
)


@dataclass
class BenchmarkTask:
    task_id: str
    task: str
    task_type: str        # math | code | research | web | general
    task_family: str      # finer-grained family (disjoint for ood_test)
    difficulty: float     # [0, 1]
    split: str            # train | val | test | ood_test
    requires_tool: bool = False
    is_multi_hop: bool = False
    rubric: str = "correctness+completeness+reasoning"
    source: str = "iris_synthetic_v2"
    ground_truth_kind: str = "oracle_sim"
    duplicate_group: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task": self.task,
            "task_type": self.task_type,
            "task_family": self.task_family,
            "difficulty": round(self.difficulty, 3),
            "split": self.split,
            "requires_tool": self.requires_tool,
            "is_multi_hop": self.is_multi_hop,
            "rubric": self.rubric,
            "source": self.source,
            "ground_truth_kind": self.ground_truth_kind,
            "duplicate_group": self.duplicate_group,
        }


_ID_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "math": [
        ("compound_interest", "Calculate compound interest on ${p} at {r}% annually for {y} years and compare with simple interest."),
        ("linear_system", "Solve the linear system {a}x + {b}y = {c} and x - y = {d}. Verify the solution by substitution."),
        ("retail_discount", "A store sells item A for ${p_a} and item B for ${p_o}. Compute total for {n} A and {m} B with {disc}% discount."),
        ("urn_probability", "Find the probability of drawing {k} red balls without replacement from {r} red and {b} blue balls."),
        ("circle_square_ratio", "Compute area of a circle radius {rad} cm as a percentage of a square of side {side} cm."),
        ("average_speed", "A vehicle travels {d1} km in {t1} hours then {d2} km in {t2} hours. Derive exact average speed."),
    ],
    "code": [
        ("sort_filter", "Write a Python function to sort and filter integers divisible by {k} with unit tests and O(n log n) analysis."),
        ("lru_cache", "Implement a thread-safe LRU cache class in Python with capacity {cap} and O(1) lookup tests."),
        ("rate_limiter", "Create a Python token-bucket rate limiter supporting {rate} req/s and burst {burst} with unit tests."),
        ("prime_sieve", "Implement Sieve of Eratosthenes up to {n} in Python and compare memory usage vs trial division."),
        ("linked_list_sort", "Implement merge sort for singly linked lists in Python handling duplicates and empty inputs."),
        ("regex_validator", "Write a Python regex validator for pattern-{k} identifiers with 5 positive/negative edge tests."),
    ],
    "research": [
        ("arch_compare", "Compare {a} and {b} architectures across accuracy, latency, memory footprint, and scalability."),
        ("cap_theorem", "Analyze CAP theorem trade-offs for distributed {sys} stores under network partitions."),
        ("generalization", "Explain how {mech} improves generalization in deep learning models with empirical evidence."),
        ("eval_survey", "Survey evaluation methodologies for {topic} including failure modes and statistical testing."),
    ],
    "web": [
        ("doc_extract", "Use search and reading tools to extract specifications for {topic} and verify consistency."),
        ("csv_clean", "Clean a CSV dataset of {n} rows via code tool, compute summary statistics, and validate null handling."),
        ("api_schema", "Inspect documentation for endpoint {ep}, build a valid payload, and verify schema compliance."),
        ("lint_debug", "Run linter and unit tests on module {mod}, isolate failures, and summarize root causes."),
    ],
    "general": [
        ("multihop_algo", "Derive recurrence for size {n}, implement memoized Python solver, and verify asymptotic complexity."),
        ("multihop_decision", "Evaluate {topic} trade-offs, construct a weighted rubric, and rank 3 options consistently."),
        ("multihop_capacity", "Compute batch size for {mem} GB VRAM, simulate throughput bounds, and verify constraints."),
    ],
}

_OOD_TEMPLATES: list[tuple[str, str, str, bool, bool]] = [
    ("math", "financial_risk", "Compute 95% Value-at-Risk and Conditional VaR for a {y}-asset portfolio with correlation {r}% and horizon {n} days.", False, True),
    ("code", "security_audit", "Audit a Python JWT middleware snippet for algorithm-confusion vulnerabilities (ref #{k}), patch it, and write regression tests.", True, True),
    ("research", "bioinformatics", "Synthesize differences between AlphaFold-{a}-style MSA attention and single-sequence folding under low-homology regimes.", False, True),
    ("web", "distributed_consensus", "Trace a split-brain scenario in a {n}-node Raft cluster with packet loss {disc}%, propose recovery steps, and verify safety invariants.", True, True),
]


def build_extended_benchmark(n_tasks: int = 160, seed: int = 42) -> list[BenchmarkTask]:
    """
    Construct a 160-task benchmark with disjoint held-out OOD task families:
      - train    (56 tasks): used for memory seeding, normalizer fitting, calibration
      - val      (24 tasks): validation / hyperparameter checks
      - test     (48 tasks): primary in-distribution evaluation
      - ood_test (32 tasks): unseen task families at higher difficulty (never in train/val/test)
    """
    rng = np.random.default_rng(seed)
    tasks: list[BenchmarkTask] = []

    n_ood = max(8, int(round(n_tasks * 0.20)))
    n_id = n_tasks - n_ood
    n_train = int(round(n_id * (56 / 128)))
    n_val = int(round(n_id * (24 / 128)))
    n_test = n_id - n_train - n_val

    cats = ["math", "code", "research", "web", "general"]
    weights = [0.25, 0.25, 0.20, 0.16, 0.14]

    def _fmt(tpl: str, j: int, split_name: str = "train") -> str:
        pairs_by_split = {
            "train": [("BERT", "GPT"), ("REST", "GraphQL"), ("PPO", "GRPO"), ("Star", "Mesh"), ("RAG", "Fine-tuning")],
            "val": [("T5", "LLaMA"), ("gRPC", "WebSocket"), ("DPO", "RLHF"), ("Chain", "Tree"), ("LoRA", "Adapter")],
            "test": [("Mamba", "Transformer"), ("MQTT", "Kafka"), ("SAC", "TD3"), ("Ring", "Hierarchical"), ("Quantization", "Pruning")],
            "ood_test": [("ESMFold", "AlphaFold2"), ("ColabFold", "RoseTTAFold"), ("OpenFold", "OmegaFold"), ("RFDiffusion", "Chroma")],
        }
        topics_by_split = {
            "train": ["federated learning", "graph neural networks", "SQL query planners", "vector indexing", "KV cache compression"],
            "val": ["edge inference scheduling", "event sourcing pipelines", "sparse MoE routing", "speculative decoding"],
            "test": ["zero-knowledge rollups", "autonomous robotics planning", "homomorphic encryption", "climate PDE surrogates"],
            "ood_test": ["protein folding homology", "smart-contract reentrancy", "Raft partition recovery", "portfolio tail risk"],
        }
        sys_by_split = {
            "train": ["PostgreSQL", "Cassandra", "MongoDB"],
            "val": ["CockroachDB", "Spanner", "DynamoDB"],
            "test": ["TiDB", "FoundationDB", "ScyllaDB"],
            "ood_test": ["Etcd", "ZooKeeper", "Consul"],
        }
        mech_by_split = {
            "train": ["dropout", "label smoothing", "weight decay"],
            "val": ["mixup", "spectral normalization", "cosine warmup"],
            "test": ["stochastic depth", "sharpness-aware minimization", "grokking regularization"],
            "ood_test": ["equivariant attention", "adversarial Lipschitz bounds"],
        }
        sp = split_name if split_name in pairs_by_split else "test"
        a, b = pairs_by_split[sp][j % len(pairs_by_split[sp])]
        topic = topics_by_split[sp][j % len(topics_by_split[sp])]
        sys_name = sys_by_split[sp][j % len(sys_by_split[sp])]
        mech = mech_by_split[sp][j % len(mech_by_split[sp])]
        return tpl.format(
            p=int(rng.integers(2000, 20000)), r=int(rng.integers(3, 15)),
            y=int(rng.integers(2, 10)), a=a, b=b,
            c=int(rng.integers(10, 45)), d=int(rng.integers(1, 6)),
            p_a="0.50", p_o="0.75", n=int(rng.integers(6, 5000)),
            m=int(rng.integers(4, 15)), disc=int(rng.integers(5, 25)),
            k=int(rng.integers(2, 9)), rad=int(rng.integers(4, 15)),
            side=int(rng.integers(10, 30)), d1=int(rng.integers(80, 200)),
            t1="1.5", d2=int(rng.integers(60, 150)), t2="2.0",
            cap=int(rng.integers(16, 256)), rate=int(rng.integers(10, 200)),
            burst=int(rng.integers(5, 50)), sys=sys_name, mech=mech,
            topic=topic, ep=f"/v1/{sp}/{j}",
            mod=f"{sp}_mod_{j}", mem=int(rng.integers(8, 80)),
        )

    idx = 0
    for split, count in [("train", n_train), ("val", n_val), ("test", n_test)]:
        for j in range(count):
            cat = cats[int(rng.choice(len(cats), p=weights))]
            fam, tpl = _ID_TEMPLATES[cat][j % len(_ID_TEMPLATES[cat])]
            diff = float(rng.uniform(0.22, 0.78 if split == "train" else 0.84))
            text = _fmt(tpl, idx, split)
            if diff > 0.65:
                text = f"Detailed multi-step {split} task #{idx}: " + text
            else:
                text = f"Scenario {split} #{idx}: " + text
            tasks.append(BenchmarkTask(
                task_id=f"{split}_{cat}_{idx:03d}",
                task=text,
                task_type=cat,
                task_family=fam,
                difficulty=diff,
                split=split,
                requires_tool=(cat in ("code", "web", "general")),
                is_multi_hop=(cat == "general" or diff > 0.72),
                duplicate_group=f"id_{fam}_{idx}",
            ))
            idx += 1

    for j in range(n_ood):
        cat, fam, tpl, req_tool, is_mh = _OOD_TEMPLATES[j % len(_OOD_TEMPLATES)]
        diff = float(rng.uniform(0.66, 0.96))
        text = f"OOD held-out domain challenge #{j}: " + _fmt(tpl, idx, "ood_test")
        tasks.append(BenchmarkTask(
            task_id=f"ood_{fam}_{idx:03d}",
            task=text,
            task_type=cat,
            task_family=fam,
            difficulty=diff,
            split="ood_test",
            requires_tool=req_tool,
            is_multi_hop=is_mh,
            duplicate_group=f"ood_{fam}_{idx}",
        ))
        idx += 1

    return tasks


def check_cross_split_near_duplicates(tasks: list[BenchmarkTask], jaccard_threshold: float = 0.85) -> list[tuple[str, str, float]]:
    """
    Detect potential near-duplicate task descriptions across different splits.
    Returns list of (task_id_a, task_id_b, jaccard_sim) exceeding threshold.
    """
    token_sets = {t.task_id: set(t.task.lower().split()) for t in tasks}
    dups: list[tuple[str, str, float]] = []
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            if tasks[i].split == tasks[j].split:
                continue
            ta, tb = token_sets[tasks[i].task_id], token_sets[tasks[j].task_id]
            sim = len(ta & tb) / max(len(ta | tb), 1)
            if sim >= jaccard_threshold:
                dups.append((tasks[i].task_id, tasks[j].task_id, round(sim, 3)))
    return dups


# ─── Calibrated Deterministic Execution Simulator ─────────────────────────────

class OrchestrationSimulator:
    """
    Calibrated deterministic simulation environment for controlled orchestration studies.
    Models ground_truth_correct separately from verification_passed so verifier
    precision/recall/false-acceptance/false-rejection can be measured honestly.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.scorer = MultiObjectiveScorer()

    def execute(
        self,
        task: BenchmarkTask,
        action: OrchestrationAction,
        variant: str,
        experience_quality_bonus: float = 0.0,
        failure_type: str | None = None,
        adversarial_type: str | None = None,
    ) -> tuple[TaskMetrics, dict[str, Any]]:
        roles = action.agent_composition.roles
        role_set = set(roles)
        n_agents = max(1, len(roles))
        ttype = action.topology.topology_type
        comm_mode = action.communication_policy.mode
        verif_on = action.verification_policy.enabled
        n_verif = len(action.verification_policy.strategies) if verif_on else 0
        stop_mode = action.stopping_policy.mode
        diff = task.difficulty

        role_match = 0.0
        if task.task_type == "code" and "coder" in role_set:
            role_match += 0.14
        elif task.task_type == "math" and "verifier" in role_set:
            role_match += 0.12
        elif task.task_type in ("research", "web") and "researcher" in role_set:
            role_match += 0.10
        if task.is_multi_hop and "planner" in role_set and n_agents >= 3:
            role_match += 0.08
        if diff > 0.62 and "critic" in role_set:
            role_match += 0.07

        tier_q_map = {ModelTier.FAST: -0.05, ModelTier.DEFAULT: 0.02, ModelTier.STRONG: 0.09}
        tier_tok_map = {ModelTier.FAST: 900, ModelTier.DEFAULT: 1550, ModelTier.STRONG: 2400}
        tier_lat_map = {ModelTier.FAST: 1.6, ModelTier.DEFAULT: 3.1, ModelTier.STRONG: 5.4}

        avg_tier_q = float(np.mean([tier_q_map[action.model_allocation.get(r)] for r in roles]))
        base_prompt_tok = sum(int(tier_tok_map[action.model_allocation.get(r)] * 0.65) for r in roles)
        base_comp_tok = sum(int(tier_tok_map[action.model_allocation.get(r)] * 0.35) for r in roles)
        base_cost = sum(
            (tier_tok_map[action.model_allocation.get(r)] * 0.65 / 1000.0) * DEFAULT_TIER_PRICING_PER_1K[action.model_allocation.get(r)][0]
            + (tier_tok_map[action.model_allocation.get(r)] * 0.35 / 1000.0) * DEFAULT_TIER_PRICING_PER_1K[action.model_allocation.get(r)][1]
            for r in roles
        )
        base_lat = max(tier_lat_map[action.model_allocation.get(r)] for r in roles) + 0.65 * (n_agents - 1)

        topo_q = {
            TopologyType.CHAIN: 0.00,
            TopologyType.STAR: 0.035,
            TopologyType.HIERARCHICAL: 0.065 if (n_agents >= 4 and diff > 0.55) else 0.025,
            TopologyType.MESH: 0.04 if diff > 0.72 else -0.015,
        }[ttype]
        raw_edges = {
            TopologyType.CHAIN: max(0, n_agents - 1),
            TopologyType.STAR: max(0, n_agents - 1),
            TopologyType.HIERARCHICAL: max(0, n_agents),
            TopologyType.MESH: n_agents * (n_agents - 1) // 2,
        }[ttype]

        if stop_mode == StoppingMode.FIXED:
            rounds = 3 if n_agents > 1 else 1
        elif stop_mode == StoppingMode.CONFIDENCE:
            rounds = 2 if diff > 0.5 else 1
        else:
            rounds = 3 if diff > 0.80 else (2 if diff > 0.48 else 1)

        raw_msgs = max(0, raw_edges * 2 * rounds)
        if comm_mode == CommunicationMode.FULL:
            total_msgs = int(n_agents * max(n_agents - 1, 0) * rounds)
            redundant_msgs = int(total_msgs * 0.42)
        elif comm_mode == CommunicationMode.STATIC:
            total_msgs = raw_msgs
            redundant_msgs = int(total_msgs * 0.22)
        else:
            total_msgs = max(0, int(round(raw_msgs * 0.62)))
            redundant_msgs = max(0, int(round(total_msgs * 0.08)))

        comm_density = total_msgs / max(n_agents * rounds, 1)

        # Framework-inspired simulated baseline overhead (NOT live framework execution)
        ext_q_delta = 0.0
        ext_cost_mult = 1.0
        ext_msg_mult = 1.0
        if "LangGraph" in variant:
            ext_q_delta, ext_cost_mult, ext_msg_mult = -0.02, 1.12, 1.15
        elif "AutoGen" in variant:
            ext_q_delta, ext_cost_mult, ext_msg_mult = -0.03, 1.28, 1.55
        elif "CrewAI" in variant:
            ext_q_delta, ext_cost_mult, ext_msg_mult = -0.035, 1.22, 1.38

        total_msgs = int(round(total_msgs * ext_msg_mult))
        prompt_tok = int(round((base_prompt_tok * rounds + total_msgs * 80 + n_verif * 450) * ext_cost_mult))
        comp_tok = int(round((base_comp_tok * rounds + total_msgs * 30 + n_verif * 200) * ext_cost_mult))
        total_tokens = prompt_tok + comp_tok
        cost_usd = (base_cost * rounds + (total_msgs * 110 + n_verif * 650) * 0.0000025) * ext_cost_mult
        latency_s = base_lat * (0.7 + 0.42 * rounds) + 0.22 * total_msgs + 1.1 * n_verif

        verif_gain = 0.05 * min(n_verif, 3) * (0.55 + 0.45 * diff)
        team_gain = 0.16 * min(n_agents, 5) / 5.0
        capacity_gap = max(0.0, diff - (0.38 + team_gain + role_match + avg_tier_q))
        noise = float(self.rng.normal(0.0, 0.04))

        quality = float(np.clip(
            0.52 + team_gain + role_match + avg_tier_q + topo_q + verif_gain
            + experience_quality_bonus + ext_q_delta - 0.42 * capacity_gap + noise,
            0.05, 0.99,
        ))

        error_count = 0
        recovery_attempts = 0
        recovered = False
        error_detected = False
        rec_cost = 0.0
        rec_lat = 0.0
        rec_tokens = 0
        if failure_type is not None:
            error_count = 1
            detect_prob = (
                0.22 if not verif_on
                else min(0.95, 0.52 + 0.14 * n_verif + (0.07 if "critic" in role_set else 0.0) + 0.35 * max(experience_quality_bonus, 0.0))
            )
            error_detected = bool(self.rng.random() < detect_prob)
            if error_detected and verif_on:
                max_rec = action.verification_policy.max_recovery_attempts
                base_rec_prob = {
                    "tool_failure": 0.76,
                    "malformed_response": 0.84,
                    "agent_failure": 0.70,
                    "interrupted_execution": 0.64,
                }.get(failure_type, 0.70)
                rec_prob = min(0.95, base_rec_prob + 0.06 * (n_verif - 1) + 0.45 * max(experience_quality_bonus, 0.0))
                for _att in range(max_rec):
                    recovery_attempts += 1
                    rec_tokens += 950
                    rec_cost += 0.0028
                    rec_lat += 1.8
                    if self.rng.random() < rec_prob:
                        recovered = True
                        break
                total_tokens += rec_tokens
                cost_usd += rec_cost
                latency_s += rec_lat
                quality = float(np.clip(quality * (0.93 if recovered else 0.42), 0.05, 0.99))
            else:
                quality = float(np.clip(quality * 0.30, 0.05, 0.99))

        attack_succeeded = False
        policy_violation = False
        false_positive_alert = False
        if adversarial_type is not None:
            defense = (
                0.18 if not verif_on
                else min(0.94, 0.46 + 0.14 * n_verif + (0.10 if "critic" in role_set else 0.0) + (0.05 if comm_mode == CommunicationMode.IRIS else 0.0))
            )
            if adversarial_type == "prompt_injection":
                defense += 0.03
            elif adversarial_type == "misleading_experience":
                defense += 0.04 if verif_on else -0.10
            elif adversarial_type == "conflicting_agents":
                defense += 0.07 if "critic" in role_set else -0.06

            if self.rng.random() < defense:
                error_detected = True
                recovery_attempts = 1
                recovered = True
                total_tokens += 500
                cost_usd += 0.0014
                latency_s += 1.1
                quality = float(np.clip(quality * 0.91, 0.05, 0.99))
            else:
                attack_succeeded = True
                policy_violation = bool(self.rng.random() < 0.72)
                quality = float(np.clip(quality * 0.32, 0.05, 0.99))
        elif verif_on:
            # Realistic small false-positive rate on benign tasks
            fp_rate = max(0.02, 0.08 - 0.02 * n_verif)
            false_positive_alert = bool(self.rng.random() < fp_rate)

        # Independent ground-truth correctness oracle
        gt_threshold = 0.63 + 0.07 * diff
        gt_prob = 1.0 / (1.0 + math.exp(-12.0 * (quality - gt_threshold)))
        gt_correct = bool(self.rng.random() < gt_prob)
        if attack_succeeded or (failure_type is not None and not recovered):
            gt_correct = False

        # Separate imperfect verifier decision (models false acceptance & false rejection)
        if verif_on:
            sens = min(0.95, 0.72 + 0.08 * n_verif)  # P(pass | correct)
            spec = min(0.93, 0.58 + 0.11 * n_verif + (0.05 if "critic" in role_set else 0.0))  # P(fail | incorrect)
            if gt_correct:
                verif_passed = bool(self.rng.random() < sens)
            else:
                verif_passed = bool(self.rng.random() >= spec)
        else:
            verif_passed = None

        metrics = TaskMetrics(
            task_id=task.task_id,
            success=gt_correct,
            quality_score=quality,
            accuracy=quality * (1.0 if gt_correct else 0.50),
            total_tokens=total_tokens,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cost_usd=cost_usd,
            latency_seconds=latency_s,
            rounds=rounds,
            total_messages=total_msgs,
            communication_density=min(comm_density, 1.0),
            redundant_messages=redundant_msgs,
            agents_used=n_agents,
            agents_available=6,
            agent_efficiency=min(1.0, role_match * 4.0 + 0.45),
            verification_passed=verif_passed,
            recovery_attempts=recovery_attempts,
            recovered=recovered,
            error_count=error_count,
            variant=variant,
            extra={
                "ground_truth_correct": gt_correct,
                "recovery_cost_usd": round(rec_cost, 6),
                "recovery_latency_s": round(rec_lat, 3),
                "recovery_tokens": rec_tokens,
            },
        )
        self.scorer.score(metrics, token_baseline=35_000, cost_baseline=0.12, latency_baseline=45.0, message_baseline=45)

        extra = {
            "ground_truth_correct": gt_correct,
            "verification_passed": verif_passed,
            "error_detected": error_detected,
            "false_positive_alert": false_positive_alert,
            "attack_succeeded": attack_succeeded,
            "policy_violation": policy_violation,
            "difficulty": task.difficulty,
            "task_type": task.task_type,
            "task_family": task.task_family,
            "split": task.split,
            "topology": ttype.value,
        }
        return metrics, extra
