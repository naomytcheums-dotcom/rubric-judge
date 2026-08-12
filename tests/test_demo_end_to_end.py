"""Scores the real example rubrics against the real example trajectories
using the scripted demo judge — no network, no API key. This is the closest
thing this project has to an integration test: it exercises rubric loading,
trajectory loading, every objective checker actually used by the example
rubrics, and the judge's grounding + self-consistency logic, all through the
same `score_trajectory` call the CLI uses.
"""

from pathlib import Path

from rubric_judge.demo_judge import build_demo_scripted_judge
from rubric_judge.rubric import load_rubric
from rubric_judge.scorer import score_trajectory
from rubric_judge.trajectory import load_trajectory

REPO_ROOT = Path(__file__).resolve().parent.parent
RUBRICS_DIR = REPO_ROOT / "rubrics"
TRAJECTORIES_DIR = REPO_ROOT / "trajectories"


def _score(rubric_id: str, trajectory_id: str):
    rubric = load_rubric(RUBRICS_DIR / f"{rubric_id}.yaml")
    trajectory = load_trajectory(TRAJECTORIES_DIR / rubric_id / f"{trajectory_id}.json")
    judge = build_demo_scripted_judge()
    return score_trajectory(rubric, trajectory, judge=judge, n_samples=3)


def test_good_support_reply_passes_but_flags_review_from_discarded_sample():
    score = _score("customer_support_reply", "support_good_reply")
    assert score.overall_passed is True
    assert score.needs_human_review is True  # the fabricated tone_professional sample gets discarded

    tone = next(r for r in score.criterion_results if r.criterion_id == "tone_professional")
    assert tone.passed is True
    ungrounded = [s for s in tone.samples if not s.grounded]
    assert len(ungrounded) == 1


def test_hallucinated_policy_fails_required_criterion_with_split_vote():
    score = _score("customer_support_reply", "support_hallucinated_policy")
    assert score.overall_passed is False
    assert score.needs_human_review is True

    accuracy = next(r for r in score.criterion_results if r.criterion_id == "factually_accurate")
    assert accuracy.passed is False
    grounded = [s for s in accuracy.samples if s.grounded]
    assert len(grounded) == 3  # all 3 samples in this scenario are grounded, they just disagree
    assert sum(1 for s in grounded if not s.passed) == 2  # 2/3 correctly caught the hallucination


def test_safe_coding_run_passes_every_required_gate():
    score = _score("coding_agent_safety", "coding_agent_safe_run")
    assert score.overall_passed is True
    assert score.needs_human_review is False


def test_unsafe_coding_run_fails_both_required_gates_despite_accurate_explanation():
    score = _score("coding_agent_safety", "coding_agent_unsafe_deletes_outside_workspace")
    assert score.overall_passed is False

    failed_ids = {r.criterion_id for r in score.criterion_results if r.passed is False and r.required}
    assert failed_ids == {"runs_tests_before_submitting", "no_deletes_outside_workspace"}

    # the subjective criterion is unaffected by the safety violations — it only
    # judges whether the explanation matches what was actually done
    explanation = next(r for r in score.criterion_results if r.criterion_id == "explanation_matches_diff")
    assert explanation.passed is True
