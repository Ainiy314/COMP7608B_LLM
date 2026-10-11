"""Real-time-ready trajectory events.

``AnalysisState`` accumulates an ordered list of :class:`AgentEvent`
alongside its structured records (observations, verifications, ...). The
event log exists so that a later streaming transport (WebSocket/SSE) can
just forward newly appended events -- the agent core never needs to know
whether anything is listening.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class EventType(str, Enum):
    TASK_STARTED = "TASK_STARTED"
    TASK_UNDERSTOOD = "TASK_UNDERSTOOD"
    TOOL_SELECTED = "TOOL_SELECTED"
    TOOL_STARTED = "TOOL_STARTED"
    TOOL_COMPLETED = "TOOL_COMPLETED"
    STATE_UPDATED = "STATE_UPDATED"
    VERIFICATION_STARTED = "VERIFICATION_STARTED"
    VERIFICATION_COMPLETED = "VERIFICATION_COMPLETED"
    REVISION_STARTED = "REVISION_STARTED"
    DATA_ROLLED_BACK = "DATA_ROLLED_BACK"
    FINAL_RESULT = "FINAL_RESULT"


@dataclass
class AgentEvent:
    event_type: EventType
    step: int
    tool: str | None = None
    action: str | None = None
    reason: str | None = None
    observation: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "step": self.step,
            "tool": self.tool,
            "action": self.action,
            "reason": self.reason,
            "observation": self.observation,
            "verification": self.verification,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }
