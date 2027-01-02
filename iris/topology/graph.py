"""IRIS — Agent Communication Graph"""
from __future__ import annotations
from dataclasses import dataclass, field
from iris.core.orchestration import TopologyConfig, TopologyType


@dataclass
class AgentGraph:
    """
    Adjacency-list representation of the agent communication graph.
    Constructed from the policy's TopologyConfig.
    """
    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    topology_type: TopologyType = TopologyType.STAR
    hub: str | None = None

    # Derived structures (built on init)
    adjacency: dict[str, list[str]] = field(default_factory=dict, init=False)

    def __post_init__(self):
        self._build_adjacency()

    def _build_adjacency(self) -> None:
        self.adjacency = {n: [] for n in self.nodes}
        for src, dst in self.edges:
            if src in self.adjacency:
                self.adjacency[src].append(dst)
            if dst in self.adjacency:
                self.adjacency[dst].append(src)  # undirected

    @classmethod
    def from_config(
        cls, config: TopologyConfig, agent_ids: list[str]
    ) -> "AgentGraph":
        # Policy edges are written with role names; agent ids are "agent_<role>".
        ids = set(agent_ids)
        def _node(name: str) -> str:
            return name if name in ids else f"agent_{name}"
        return cls(
            nodes=agent_ids,
            edges=[(_node(a), _node(b)) for a, b in config.edges],
            topology_type=config.topology_type,
            hub=config.hub_agent,
        )

    def neighbors(self, node: str) -> list[str]:
        return self.adjacency.get(node, [])

    def can_communicate(self, src: str, dst: str) -> bool:
        return dst in self.adjacency.get(src, [])

    @property
    def density(self) -> float:
        n = len(self.nodes)
        if n <= 1:
            return 0.0
        max_edges = n * (n - 1) / 2
        return len(self.edges) / max_edges

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "edges": [{"source": s, "target": t} for s, t in self.edges],
            "topology_type": self.topology_type.value,
            "hub": self.hub,
            "density": self.density,
        }
