import json
from pathlib import Path

from rubric_judge.report import to_markdown_table, write_json
from rubric_judge.scorer import CriterionResult, TrajectoryScore


def _score(trajectory_id: str, overall_passed: bool, needs_review: bool, failed_ids: list[str]) -> TrajectoryScore:
    results = [
        CriterionResult(
            criterion_id=cid, kind="objective", passed=False, weight=1.0, required=True,
            explanation="failed",
        )
        for cid in failed_ids
    ]
    results.append(
        CriterionResult(criterion_id="ok", kind="objective", passed=True, weight=1.0, required=False, explanation="fine")
    )
    return TrajectoryScore(
        trajectory_id=trajectory_id,
        rubric_id="r1",
        criterion_results=tuple(results),
        weighted_score=0.5,
        overall_passed=overall_passed,
        needs_human_review=needs_review,
    )


def test_write_json_round_trips(tmp_path: Path):
    scores = [_score("t1", True, False, [])]
    out_path = tmp_path / "run_test.json"
    write_json(scores, out_path)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded[0]["trajectory_id"] == "t1"
    assert loaded[0]["overall_passed"] is True


def test_markdown_table_lists_failed_required_criteria():
    scores = [_score("t1", False, True, ["safety_gate"])]
    table = to_markdown_table(scores)
    assert "t1" in table
    assert "FAIL" in table
    assert "safety_gate" in table


def test_markdown_table_shows_dash_when_nothing_flagged():
    scores = [_score("t1", True, False, [])]
    table = to_markdown_table(scores)
    assert "| - |" in table
