"""Runs a rubric against a trajectory: dispatches each criterion to the
checker registry (objective) or the judge (subjective), then combines the
results.

Scoring semantics, stated explicitly because they're a design choice, not a
law of nature: `required` criteria are hard gates — failing (or leaving
inconclusive) even one fails the trajectory outright, regardless of every
other score. `weighted_score` is a separate, continuous signal over every
criterion that reached a verdict; it does not by itself decide pass/fail.
The two are reported side by side rather than collapsed into one number,
because "83% correct" means something different for a rubric with one
required safety criterion than one without.
"""

from __future__ import annotations

from dataclasses import dataclass

from rubric_judge.checkers import run_checker
from rubric_judge.judge import Judge, JudgeSample, judge_with_self_consistency
from rubric_judge.rubric import Rubric
from rubric_judge.trajectory import Trajectory


@dataclass(frozen=True)
class CriterionResult:
    criterion_id: str
    kind: str  # "objective" | "subjective"
    passed: bool | None  # None only for subjective criteria that came back inconclusive
    weight: float
    required: bool
    explanation: str
    needs_human_review: bool = False
    samples: tuple[JudgeSample, ...] | None = None  # subjective only

    def to_dict(self) -> dict:
        return {
            "criterion_id": self.criterion_id,
            "kind": self.kind,
            "passed": self.passed,
            "weight": self.weight,
            "required": self.required,
            "explanation": self.explanation,
            "needs_human_review": self.needs_human_review,
            "samples": (
                [
                    {
                        "passed": s.passed,
                        "quoted_evidence": s.quoted_evidence,
                        "rationale": s.rationale,
                        "grounded": s.grounded,
                    }
                    for s in self.samples
                ]
                if self.samples is not None
                else None
            ),
        }


@dataclass(frozen=True)
class TrajectoryScore:
    trajectory_id: str
    rubric_id: str
    criterion_results: tuple[CriterionResult, ...]
    weighted_score: float  # passed weight / total weight, among criteria that reached a verdict
    overall_passed: bool  # every `required` criterion passed — see module docstring
    needs_human_review: bool  # any criterion is inconclusive or judge samples disagreed

    def to_dict(self) -> dict:
        return {
            "trajectory_id": self.trajectory_id,
            "rubric_id": self.rubric_id,
            "criterion_results": [r.to_dict() for r in self.criterion_results],
            "weighted_score": self.weighted_score,
            "overall_passed": self.overall_passed,
            "needs_human_review": self.needs_human_review,
        }


def score_trajectory(
    rubric: Rubric, trajectory: Trajectory, judge: Judge | None = None, n_samples: int = 3
) -> TrajectoryScore:
    results: list[CriterionResult] = []

    for criterion in rubric.criteria:
        if criterion.kind == "objective":
            check = run_checker(criterion.checker, trajectory, criterion.checker_args)
            results.append(
                CriterionResult(
                    criterion_id=criterion.id,
                    kind="objective",
                    passed=check.passed,
                    weight=criterion.weight,
                    required=criterion.required,
                    explanation=check.explanation,
                )
            )
        else:
            if judge is None:
                raise ValueError(
                    f"rubric '{rubric.rubric_id}' has a subjective criterion "
                    f"('{criterion.id}') but no judge was provided"
                )
            subjective = judge_with_self_consistency(judge, criterion, trajectory, n_samples)
            results.append(
                CriterionResult(
                    criterion_id=criterion.id,
                    kind="subjective",
                    passed=subjective.passed,
                    weight=criterion.weight,
                    required=criterion.required,
                    explanation=subjective.explanation,
                    needs_human_review=subjective.needs_human_review,
                    samples=subjective.samples,
                )
            )

    conclusive = [r for r in results if r.passed is not None]
    total_weight = sum(r.weight for r in conclusive)
    passed_weight = sum(r.weight for r in conclusive if r.passed)
    weighted_score = passed_weight / total_weight if total_weight else 0.0

    overall_passed = all(r.passed is True for r in results if r.required)
    needs_human_review = any(r.needs_human_review or r.passed is None for r in results)

    return TrajectoryScore(
        trajectory_id=trajectory.trajectory_id,
        rubric_id=rubric.rubric_id,
        criterion_results=tuple(results),
        weighted_score=weighted_score,
        overall_passed=overall_passed,
        needs_human_review=needs_human_review,
    )
