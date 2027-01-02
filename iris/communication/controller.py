"""
IRIS — Communication Controller
Gates inter-agent messages based on topology, relevance, and policy.
Tracks message counts, density, and prunes redundant communication.
"""
from __future__ import annotations
import asyncio
import logging
from iris.communication.message import Message
from iris.core.orchestration import CommunicationPolicy, CommunicationMode
from iris.topology.graph import AgentGraph

logger = logging.getLogger(__name__)


class CommunicationController:
    """
    Enforces IRIS communication policy:
    - Allows only topology-valid message pairs
    - Prunes low-relevance messages
    - Tracks communication stats for evaluation
    """

    def __init__(
        self,
        policy: CommunicationPolicy,
        graph: AgentGraph,
    ):
        self._policy = policy
        self._graph = graph
        self._messages: list[Message] = []
        self._pruned_count = 0
        self._round_count: dict[int, int] = {}

    async def send(self, message: Message) -> bool:
        """
        Attempt to route a message. Returns True if delivered, False if pruned.
        """
        # Full communication mode: allow everything
        if self._policy.mode == CommunicationMode.FULL:
            self._deliver(message)
            return True

        # Static mode: respect predefined graph only
        if self._policy.mode == CommunicationMode.STATIC:
            if self._graph.can_communicate(message.sender_id, message.recipient_id):
                self._deliver(message)
                return True
            self._prune(message, "not in static graph")
            return False

        # IRIS mode: full policy enforcement
        return await self._iris_route(message)

    async def _iris_route(self, message: Message) -> bool:
        # 1. Check topology allows this pair
        if message.recipient_id and not self._graph.can_communicate(
            message.sender_id, message.recipient_id
        ):
            self._prune(message, "topology violation")
            return False

        # 2. Check per-round message budget
        round_count = self._round_count.get(message.round_num, 0)
        if round_count >= self._policy.max_messages_per_round:
            self._prune(message, "round budget exceeded")
            return False

        # 3. Check relevance threshold
        if message.relevance_score < self._policy.relevance_threshold:
            self._prune(message, f"low relevance ({message.relevance_score:.2f})")
            return False

        # 4. Prune redundant messages
        if self._policy.prune_redundant and self._is_redundant(message):
            self._prune(message, "redundant content")
            return False

        self._deliver(message)
        return True

    def _deliver(self, message: Message) -> None:
        self._messages.append(message)
        self._round_count[message.round_num] = (
            self._round_count.get(message.round_num, 0) + 1
        )
        logger.debug("MSG [%s → %s]: %s", message.sender_role, message.recipient_role,
                     message.content[:60])

    def _prune(self, message: Message, reason: str) -> None:
        message.is_pruned = True
        self._pruned_count += 1
        logger.debug("PRUNED [%s → %s] reason=%s", message.sender_role,
                     message.recipient_role, reason)

    def _is_redundant(self, message: Message) -> bool:
        """Simple redundancy check: exact content match in last 5 messages."""
        recent = [m for m in self._messages[-5:]
                  if m.sender_id == message.sender_id and m.recipient_id == message.recipient_id]
        return any(m.content.strip() == message.content.strip() for m in recent)

    def get_messages(self, round_num: int | None = None) -> list[Message]:
        if round_num is None:
            return self._messages
        return [m for m in self._messages if m.round_num == round_num]

    def stats(self) -> dict:
        total = len(self._messages)
        n_agents = len(self._graph.nodes)
        rounds = len(self._round_count)
        density = total / max(n_agents * rounds, 1) if rounds > 0 else 0.0
        return {
            "total_messages": total,
            "pruned_messages": self._pruned_count,
            "redundancy_rate": self._pruned_count / max(total + self._pruned_count, 1),
            "communication_density": density,
            "messages_per_round": {r: c for r, c in self._round_count.items()},
        }
