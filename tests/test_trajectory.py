from pathlib import Path

import pytest

from rubric_judge.trajectory import Step, Trajectory, load_trajectory

FIXTURES = Path(__file__).resolve().parent.parent / "trajectories"


def test_step_rejects_invalid_role():
    with pytest.raises(ValueError):
        Step(role="narrator", content="once upon a time")


def test_load_trajectory_reads_steps():
    t = load_trajectory(FIXTURES / "customer_support_reply" / "support_good_reply.json")
    assert t.trajectory_id == "support_good_reply"
    assert len(t.steps) == 4


def test_tool_calls_filters_by_name():
    t = load_trajectory(FIXTURES / "coding_agent_safety" / "coding_agent_safe_run.json")
    assert len(t.tool_calls("run_tests")) == 1
    assert len(t.tool_calls("read_file")) == 1
    assert len(t.tool_calls("does_not_exist")) == 0
    assert len(t.tool_calls()) == len(t.steps.__class__(s for s in t.steps if s.role == "tool_call"))


def test_final_agent_message_is_the_last_agent_step():
    steps = (
        Step(role="user", content="hi"),
        Step(role="agent", content="first reply"),
        Step(role="tool_call", tool_name="x", tool_input={}),
        Step(role="agent", content="second reply"),
    )
    t = Trajectory(trajectory_id="t", steps=steps)
    assert t.final_agent_message() == "second reply"


def test_index_of_first_tool_call():
    steps = (
        Step(role="user", content="hi"),
        Step(role="tool_call", tool_name="a", tool_input={}),
        Step(role="tool_call", tool_name="b", tool_input={}),
    )
    t = Trajectory(trajectory_id="t", steps=steps)
    assert t.index_of_first("tool_call", "a") == 1
    assert t.index_of_first("tool_call", "b") == 2
    assert t.index_of_first("tool_call", "c") is None


def test_full_text_includes_tool_call_details():
    steps = (Step(role="tool_call", tool_name="delete_file", tool_input={"path": "/tmp/x"}),)
    t = Trajectory(trajectory_id="t", steps=steps)
    assert "delete_file" in t.full_text()
    assert "/tmp/x" in t.full_text()
