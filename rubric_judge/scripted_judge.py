"""A hardcoded, non-LLM stand-in for `Judge`. Not intelligent, calls no API —
returns canned samples from a script keyed by (trajectory_id, criterion_id),
one per call, cycling if a self-consistency run asks for more samples than
were scripted. It exists so `judge_with_self_consistency`'s actual logic —
grounding rejection, majority vote, disagreement flagging — can be unit
tested exactly, including scenarios (fabricated quotes, split votes) that
would be flaky and slow to provoke reliably from a real model.

Grounding is still computed for real here, not scripted — a canned quote
that isn't actually in the trajectory's text is discarded exactly the way a
fabricated quote from `ClaudeJudge` would be. That's the point: this fixture
proves the rejection logic works, not just that it's wired up.
"""

from __future__ import annotations

from dataclasses import dataclass

from rubric_judge.judge import Judge, JudgeSample
from rubric_judge.rubric import Criterion
from rubric_judge.trajectory import Trajectory


@dataclass(frozen=True)
class ScriptedSample:
    passed: bool
    quoted_evidence: str
    rationale: str = ""


class ScriptedJudge(Judge):
    def __init__(self, script: dict[tuple[str, str], list[ScriptedSample]]) -> None:
        self._script = {key: list(samples) for key, samples in script.items()}
        self._cursor: dict[tuple[str, str], int] = {}

    def sample(self, criterion: Criterion, trajectory: Trajectory) -> JudgeSample:
        key = (trajectory.trajectory_id, criterion.id)
        samples = self._script.get(key)
        if not samples:
            raise KeyError(f"ScriptedJudge has no canned samples for {key}")

        index = self._cursor.get(key, 0)
        scripted = samples[index % len(samples)]
        self._cursor[key] = index + 1

        grounded = bool(scripted.quoted_evidence.strip()) and scripted.quoted_evidence in trajectory.full_text()
        return JudgeSample(
            passed=scripted.passed,
            quoted_evidence=scripted.quoted_evidence,
            rationale=scripted.rationale,
            grounded=grounded,
        )
