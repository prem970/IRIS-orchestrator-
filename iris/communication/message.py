"""IRIS — Message Dataclass and Routing"""
from __future__ import annotations
import time, uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    """A message sent between agents via the IRIS communication bus."""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender_id: str = ""
    sender_role: str = ""
    recipient_id: str = ""    # "" = broadcast
    recipient_role: str = ""
    content: str = ""
    message_type: str = "info"  # info | request | response | error
    round_num: int = 0
    relevance_score: float = 1.0
    is_pruned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender_role": self.sender_role,
            "recipient_role": self.recipient_role,
            "content": self.content[:200],
            "message_type": self.message_type,
            "round_num": self.round_num,
            "relevance_score": self.relevance_score,
            "is_pruned": self.is_pruned,
            "timestamp": self.timestamp,
        }
