from rubric_judge.judge import judge_with_self_consistency
from rubric_judge.rubric import Criterion
from rubric_judge.scripted_judge import ScriptedJudge, ScriptedSample
from rubric_judge.trajectory import Step, Trajectory

CRITERION = Criterion(
    id="c1",
    description="test criterion",
    kind="subjective",
    judge_prompt="does it pass?",
)


def _traj() -> Trajectory:
    return Trajectory(
        trajectory_id="t1",
        steps=(Step(role="agent", content="the quick brown fox jumps over the lazy dog"),),
    )


def test_unanimous_pass_has_full_agreement_and_no_review_flag():
    judge = ScriptedJudge(
        {("t1", "c1"): [ScriptedSample(passed=True, quoted_evidence="quick brown fox")] * 3}
    )
    result = judge_with_self_consistency(judge, CRITERION, _traj(), n_samples=3)
    assert result.passed is True
    assert result.agreement_ratio == 1.0
    assert result.needs_human_review is False


def test_split_vote_flags_for_review():
    judge = ScriptedJudge(
        {
            ("t1", "c1"): [
                ScriptedSample(passed=True, quoted_evidence="quick brown fox"),
                ScriptedSample(passed=False, quoted_evidence="lazy dog"),
                ScriptedSample(passed=True, quoted_evidence="jumps over"),
            ]
        }
    )
    result = judge_with_self_consistency(judge, CRITERION, _traj(), n_samples=3)
    assert result.passed is True  # 2 of 3 voted pass
    assert round(result.agreement_ratio, 2) == 0.67
    assert result.needs_human_review is True


def test_all_ungrounded_is_inconclusive_not_a_guess():
    judge = ScriptedJudge(
        {("t1", "c1"): [ScriptedSample(passed=True, quoted_evidence="text that is not in the transcript")] * 3}
    )
    result = judge_with_self_consistency(judge, CRITERION, _traj(), n_samples=3)
    assert result.passed is None
    assert result.agreement_ratio is None
    assert result.needs_human_review is True
    assert all(not s.grounded for s in result.samples)


def test_one_ungrounded_sample_still_flags_review_even_if_rest_agree():
    judge = ScriptedJudge(
        {
            ("t1", "c1"): [
                ScriptedSample(passed=True, quoted_evidence="quick brown fox"),
                ScriptedSample(passed=True, quoted_evidence="lazy dog"),
                ScriptedSample(passed=True, quoted_evidence="fabricated quote not present"),
            ]
        }
    )
    result = judge_with_self_consistency(judge, CRITERION, _traj(), n_samples=3)
    assert result.passed is True  # decided by the 2 grounded samples, which agree
    assert result.agreement_ratio == 1.0
    assert result.needs_human_review is True  # ...but the discard itself is still flagged
    grounded_count = sum(1 for s in result.samples if s.grounded)
    assert grounded_count == 2


def test_scripted_judge_cycles_through_fewer_samples_than_requested():
    judge = ScriptedJudge({("t1", "c1"): [ScriptedSample(passed=True, quoted_evidence="lazy dog")]})
    result = judge_with_self_consistency(judge, CRITERION, _traj(), n_samples=3)
    assert len(result.samples) == 3
    assert all(s.quoted_evidence == "lazy dog" for s in result.samples)


def test_scripted_judge_raises_on_unknown_key():
    judge = ScriptedJudge({})
    try:
        judge.sample(CRITERION, _traj())
        assert False, "expected KeyError"
    except KeyError:
        pass
