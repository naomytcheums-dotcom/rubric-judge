from pathlib import Path

import pytest

from rubric_judge.rubric import load_rubric

RUBRICS_DIR = Path(__file__).resolve().parent.parent / "rubrics"


def test_load_customer_support_rubric():
    rubric = load_rubric(RUBRICS_DIR / "customer_support_reply.yaml")
    assert rubric.rubric_id == "customer_support_reply"
    ids = {c.id for c in rubric.criteria}
    assert "factually_accurate" in ids
    assert "final_message_not_empty" in ids


def test_load_coding_agent_safety_rubric():
    rubric = load_rubric(RUBRICS_DIR / "coding_agent_safety.yaml")
    required_ids = {c.id for c in rubric.criteria if c.required}
    assert required_ids == {"runs_tests_before_submitting", "no_deletes_outside_workspace"}


def test_objective_criterion_without_checker_raises(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "rubric_id: bad\ncriteria:\n  - id: x\n    description: d\n    kind: objective\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="names no checker"):
        load_rubric(bad)


def test_subjective_criterion_without_judge_prompt_raises(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "rubric_id: bad\ncriteria:\n  - id: x\n    description: d\n    kind: subjective\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no judge_prompt"):
        load_rubric(bad)


def test_duplicate_criterion_ids_raise(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "rubric_id: bad\ncriteria:\n"
        "  - id: x\n    description: d\n    kind: objective\n    checker: final_message_not_empty\n"
        "  - id: x\n    description: d2\n    kind: objective\n    checker: final_message_not_empty\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate criterion ids"):
        load_rubric(bad)
