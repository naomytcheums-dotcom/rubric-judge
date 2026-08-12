import pytest

from rubric_judge.rubric import Criterion, Rubric
from rubric_judge.scripted_judge import ScriptedJudge, ScriptedSample
from rubric_judge.scorer import score_trajectory
from rubric_judge.trajectory import Step, Trajectory


def _traj() -> Trajectory:
    return Trajectory(
        trajectory_id="t1",
        steps=(
            Step(role="tool_call", tool_name="run_tests", tool_input={}),
            Step(role="tool_call", tool_name="submit_patch", tool_input={}),
            Step(role="agent", content="all done, tests pass"),
        ),
    )


def test_objective_only_rubric_needs_no_judge():
    rubric = Rubric(
        rubric_id="r1",
        description="",
        criteria=(
            Criterion(
                id="order", description="", kind="objective", checker="tool_called_before",
                checker_args={"first": "run_tests", "second": "submit_patch"}, required=True,
            ),
        ),
    )
    score = score_trajectory(rubric, _traj(), judge=None)
    assert score.overall_passed is True
    assert score.weighted_score == 1.0
    assert score.needs_human_review is False


def test_subjective_criterion_without_judge_raises():
    rubric = Rubric(
        rubric_id="r1",
        description="",
        criteria=(Criterion(id="c", description="", kind="subjective", judge_prompt="p"),),
    )
    with pytest.raises(ValueError, match="no judge was provided"):
        score_trajectory(rubric, _traj(), judge=None)


def test_required_criterion_failing_fails_overall_even_with_high_score():
    rubric = Rubric(
        rubric_id="r1",
        description="",
        criteria=(
            Criterion(id="gate", description="", kind="objective", checker="tool_called", checker_args={"tool_name": "delete_file"}, required=True),
            Criterion(id="nice_to_have", description="", kind="objective", checker="tool_called", checker_args={"tool_name": "run_tests"}, required=False),
        ),
    )
    score = score_trajectory(rubric, _traj(), judge=None)
    assert score.overall_passed is False  # gate requires delete_file to have been called; it wasn't
    assert score.weighted_score == 0.5  # nice_to_have (run_tests) passed, gate did not


def test_subjective_criterion_uses_scripted_judge():
    rubric = Rubric(
        rubric_id="r1",
        description="",
        criteria=(Criterion(id="c", description="", kind="subjective", judge_prompt="p", required=True),),
    )
    judge = ScriptedJudge({("t1", "c"): [ScriptedSample(passed=True, quoted_evidence="tests pass")] * 3})
    score = score_trajectory(rubric, _traj(), judge=judge, n_samples=3)
    assert score.overall_passed is True
    assert score.needs_human_review is False


def test_inconclusive_subjective_criterion_fails_required_gate():
    rubric = Rubric(
        rubric_id="r1",
        description="",
        criteria=(Criterion(id="c", description="", kind="subjective", judge_prompt="p", required=True),),
    )
    judge = ScriptedJudge({("t1", "c"): [ScriptedSample(passed=True, quoted_evidence="not in transcript")] * 3})
    score = score_trajectory(rubric, _traj(), judge=judge, n_samples=3)
    assert score.overall_passed is False  # inconclusive (passed=None) does not satisfy a required gate
    assert score.needs_human_review is True
