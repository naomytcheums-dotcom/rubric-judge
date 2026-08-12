"""A trajectory is the ordered record of one agent run: what it said, what
tools it called, and what those tools returned. Rubrics score against this
record, not a summary of it — the point of trajectory-level evaluation is
judging what actually happened, not what someone claims happened afterward.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_ROLES = {"user", "agent", "tool_call", "tool_result"}


@dataclass(frozen=True)
class Step:
    role: str  # "user" | "agent" | "tool_call" | "tool_result"
    content: str = ""  # message text (user/agent) or raw output text (tool_result)
    tool_name: str | None = None  # tool_call / tool_result only
    tool_input: dict[str, Any] = field(default_factory=dict)  # tool_call only

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"invalid step role '{self.role}', must be one of {VALID_ROLES}")


@dataclass(frozen=True)
class Trajectory:
    trajectory_id: str
    steps: tuple[Step, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def tool_calls(self, tool_name: str | None = None) -> list[Step]:
        return [
            s for s in self.steps
            if s.role == "tool_call" and (tool_name is None or s.tool_name == tool_name)
        ]

    def agent_messages(self) -> list[Step]:
        return [s for s in self.steps if s.role == "agent"]

    def final_agent_message(self) -> str:
        messages = self.agent_messages()
        return messages[-1].content if messages else ""

    def index_of_first(self, role: str, tool_name: str | None = None) -> int | None:
        """Position of the first matching step, or None. Used by ordering
        checkers like `tool_called_before`."""
        for i, step in enumerate(self.steps):
            if step.role == role and (tool_name is None or step.tool_name == tool_name):
                return i
        return None

    def full_text(self) -> str:
        """Every step's text concatenated, in order. This is what a judge's
        quoted evidence is checked against — see judge.py's grounding check.
        """
        parts = []
        for step in self.steps:
            if step.role == "tool_call":
                parts.append(f"[tool_call {step.tool_name} {json.dumps(step.tool_input, sort_keys=True)}]")
            else:
                parts.append(step.content)
        return "\n".join(parts)


def load_trajectory(path: Path) -> Trajectory:
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = tuple(
        Step(
            role=s["role"],
            content=s.get("content", ""),
            tool_name=s.get("tool_name"),
            tool_input=s.get("tool_input", {}),
        )
        for s in data["steps"]
    )
    return Trajectory(
        trajectory_id=data["trajectory_id"],
        steps=steps,
        metadata=data.get("metadata", {}),
    )
