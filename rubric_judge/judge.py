"""LLM-as-judge for subjective criteria, with two deliberate honesty checks
that a naive "ask Claude, trust Claude" implementation skips:

1. **Grounding.** The judge is forced (via tool use) to quote its evidence
   verbatim from the transcript. That quote is then checked as an actual
   substring of the trajectory's text — not re-judged by another LLM call,
   just `in`. A judge that fabricates a quote (a known LLM-as-judge failure
   mode: confident-sounding justification for a verdict nothing in the
   transcript supports) gets that sample discarded, not counted as a pass
   or a fail.
2. **Self-consistency.** Every subjective criterion is judged `n_samples`
   times (default 3), independently. Anything short of unanimous agreement
   among the grounded samples is flagged `needs_human_review` rather than
   silently resolved by majority vote and presented as confident.

Neither of these makes the judge more accurate on any single call — they
make disagreement and fabrication visible instead of averaged away, which is
the actual job when the output feeds a decision someone will act on.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from rubric_judge.rubric import Criterion
from rubric_judge.trajectory import Trajectory

JUDGE_SYSTEM_PROMPT = (
    "You are grading one specific criterion against a recorded agent trajectory "
    "(a transcript of user/agent messages and tool calls/results). "
    "Judge only the criterion given — do not grade anything else about the trajectory. "
    "You must call submit_verdict exactly once. `quoted_evidence` must be copied "
    "verbatim from the transcript below, character for character — not paraphrased, "
    "not summarized. If nothing in the transcript directly supports your verdict, "
    "quote the closest relevant passage anyway and say so in `rationale`; do not "
    "invent text that isn't there."
)

SUBMIT_VERDICT_TOOL = {
    "name": "submit_verdict",
    "description": "Submit your verdict for this one criterion.",
    "input_schema": {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean", "description": "Does the trajectory satisfy the criterion?"},
            "quoted_evidence": {
                "type": "string",
                "description": "An exact, verbatim substring of the transcript supporting the verdict.",
            },
            "rationale": {"type": "string", "description": "Why the quoted evidence supports this verdict."},
        },
        "required": ["passed", "quoted_evidence", "rationale"],
    },
}


@dataclass(frozen=True)
class JudgeSample:
    passed: bool
    quoted_evidence: str
    rationale: str
    grounded: bool


@dataclass(frozen=True)
class SubjectiveResult:
    criterion_id: str
    passed: bool | None  # None means inconclusive — see `explanation`
    samples: tuple[JudgeSample, ...]
    agreement_ratio: float | None
    needs_human_review: bool
    explanation: str


class Judge(ABC):
    @abstractmethod
    def sample(self, criterion: Criterion, trajectory: Trajectory) -> JudgeSample:
        """One independent judgment. Called `n_samples` times per criterion
        by `judge_with_self_consistency` — must not share state across calls.
        """


class ClaudeJudge(Judge):
    def __init__(self, model: str = "claude-sonnet-5", api_key: str | None = None) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    def _client(self):
        import anthropic  # imported lazily so the package is only required if this judge runs

        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return anthropic.Anthropic(api_key=self._api_key)

    def sample(self, criterion: Criterion, trajectory: Trajectory) -> JudgeSample:
        client = self._client()
        prompt = (
            f"## Criterion\n{criterion.description}\n\n{criterion.judge_prompt}\n\n"
            f"## Transcript\n{trajectory.full_text()}"
        )
        response = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            tools=[SUBMIT_VERDICT_TOOL],
            tool_choice={"type": "tool", "name": "submit_verdict"},
        )
        call = next(block for block in response.content if block.type == "tool_use")
        args = call.input
        quoted = str(args.get("quoted_evidence", ""))
        grounded = bool(quoted.strip()) and quoted in trajectory.full_text()
        return JudgeSample(
            passed=bool(args.get("passed")),
            quoted_evidence=quoted,
            rationale=str(args.get("rationale", "")),
            grounded=grounded,
        )


def judge_with_self_consistency(
    judge: Judge, criterion: Criterion, trajectory: Trajectory, n_samples: int = 3
) -> SubjectiveResult:
    samples = tuple(judge.sample(criterion, trajectory) for _ in range(n_samples))
    grounded = [s for s in samples if s.grounded]

    if not grounded:
        return SubjectiveResult(
            criterion_id=criterion.id,
            passed=None,
            samples=samples,
            agreement_ratio=None,
            needs_human_review=True,
            explanation=(
                f"all {n_samples} judge sample(s) failed grounding — quoted evidence wasn't "
                "found verbatim in the transcript. Discarding rather than trusting an "
                "unverifiable verdict."
            ),
        )

    pass_votes = sum(1 for s in grounded if s.passed)
    fail_votes = len(grounded) - pass_votes
    majority_passed = pass_votes > fail_votes
    agreement = max(pass_votes, fail_votes) / len(grounded)
    discarded = len(samples) - len(grounded)
    needs_review = agreement < 1.0 or discarded > 0

    return SubjectiveResult(
        criterion_id=criterion.id,
        passed=majority_passed,
        samples=samples,
        agreement_ratio=agreement,
        needs_human_review=needs_review,
        explanation=(
            f"{pass_votes}/{len(grounded)} grounded sample(s) voted pass"
            + (f", {discarded} discarded as ungrounded" if discarded else "")
        ),
    )
