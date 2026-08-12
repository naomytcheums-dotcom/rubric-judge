"""A rubric is a list of criteria a trajectory is scored against. Every
criterion is either `objective` (a plain Python check — deterministic, no
LLM involved, see checkers.py) or `subjective` (routed to an LLM judge, see
judge.py). Mixing both in one file is the whole design point: don't spend an
LLM call verifying something a regex can prove, and don't pretend a regex
can verify tone or factual accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_KINDS = {"objective", "subjective"}


@dataclass(frozen=True)
class Criterion:
    id: str
    description: str
    kind: str  # "objective" | "subjective"
    weight: float = 1.0
    required: bool = False  # failing this fails the whole trajectory, regardless of weighted score
    checker: str | None = None  # objective only: name registered in checkers.CHECKERS
    checker_args: dict[str, Any] = field(default_factory=dict)
    judge_prompt: str | None = None  # subjective only: the question put to the judge


@dataclass(frozen=True)
class Rubric:
    rubric_id: str
    description: str
    criteria: tuple[Criterion, ...]


def load_rubric(path: Path) -> Rubric:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    criteria = tuple(
        Criterion(
            id=c["id"],
            description=c["description"],
            kind=c["kind"],
            weight=c.get("weight", 1.0),
            required=c.get("required", False),
            checker=c.get("checker"),
            checker_args=c.get("checker_args", {}) or {},
            judge_prompt=c.get("judge_prompt"),
        )
        for c in data["criteria"]
    )
    _validate(criteria)
    return Rubric(
        rubric_id=data["rubric_id"], description=data.get("description", ""), criteria=criteria
    )


def _validate(criteria: tuple[Criterion, ...]) -> None:
    ids = [c.id for c in criteria]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate criterion ids: {sorted(duplicates)}")

    for c in criteria:
        if c.kind not in VALID_KINDS:
            raise ValueError(f"criterion '{c.id}' has unknown kind '{c.kind}', must be one of {VALID_KINDS}")
        if c.kind == "objective" and not c.checker:
            raise ValueError(f"criterion '{c.id}' is objective but names no checker")
        if c.kind == "subjective" and not c.judge_prompt:
            raise ValueError(f"criterion '{c.id}' is subjective but has no judge_prompt")
