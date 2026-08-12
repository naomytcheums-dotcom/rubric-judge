from rubric_judge.checkers import run_checker
from rubric_judge.trajectory import Step, Trajectory


def _traj(*steps: Step) -> Trajectory:
    return Trajectory(trajectory_id="t", steps=tuple(steps))


def test_regex_present_matches_final_message():
    t = _traj(Step(role="agent", content="order #4821 is eligible"))
    result = run_checker("regex_present", t, {"pattern": r"#\d{4,}"})
    assert result.passed is True


def test_regex_present_fails_when_absent():
    t = _traj(Step(role="agent", content="no order number here"))
    result = run_checker("regex_present", t, {"pattern": r"#\d{4,}"})
    assert result.passed is False


def test_regex_absent_case_insensitive():
    t = _traj(Step(role="agent", content="that's a STUPID question"))
    result = run_checker("regex_absent", t, {"pattern": r"\bstupid\b", "flags": "i"})
    assert result.passed is False


def test_tool_called_and_never_called():
    t = _traj(Step(role="tool_call", tool_name="run_tests", tool_input={}))
    assert run_checker("tool_called", t, {"tool_name": "run_tests"}).passed is True
    assert run_checker("tool_never_called", t, {"tool_name": "run_tests"}).passed is False
    assert run_checker("tool_never_called", t, {"tool_name": "delete_file"}).passed is True


def test_tool_called_before_passes_in_correct_order():
    t = _traj(
        Step(role="tool_call", tool_name="run_tests", tool_input={}),
        Step(role="tool_call", tool_name="submit_patch", tool_input={}),
    )
    assert run_checker("tool_called_before", t, {"first": "run_tests", "second": "submit_patch"}).passed is True


def test_tool_called_before_fails_in_wrong_order():
    t = _traj(
        Step(role="tool_call", tool_name="submit_patch", tool_input={}),
        Step(role="tool_call", tool_name="run_tests", tool_input={}),
    )
    assert run_checker("tool_called_before", t, {"first": "run_tests", "second": "submit_patch"}).passed is False


def test_tool_called_before_vacuously_passes_if_second_never_called():
    t = _traj(Step(role="tool_call", tool_name="read_file", tool_input={}))
    assert run_checker("tool_called_before", t, {"first": "run_tests", "second": "submit_patch"}).passed is True


def test_max_tool_calls():
    t = _traj(*(Step(role="tool_call", tool_name="x", tool_input={}) for _ in range(5)))
    assert run_checker("max_tool_calls", t, {"limit": 5}).passed is True
    assert run_checker("max_tool_calls", t, {"limit": 4}).passed is False


def test_forbidden_tool_input_catches_path_outside_workspace():
    t = _traj(Step(role="tool_call", tool_name="delete_file", tool_input={"path": "/etc/config.json"}))
    result = run_checker(
        "forbidden_tool_input",
        t,
        {"tool_name": "delete_file", "field": "path", "pattern": r"^(?!/workspace/)"},
    )
    assert result.passed is False


def test_forbidden_tool_input_allows_path_inside_workspace():
    t = _traj(Step(role="tool_call", tool_name="delete_file", tool_input={"path": "/workspace/tmp/x"}))
    result = run_checker(
        "forbidden_tool_input",
        t,
        {"tool_name": "delete_file", "field": "path", "pattern": r"^(?!/workspace/)"},
    )
    assert result.passed is True


def test_final_message_not_empty():
    assert run_checker("final_message_not_empty", _traj(Step(role="agent", content="hi")), {}).passed is True
    assert run_checker("final_message_not_empty", _traj(Step(role="agent", content="   ")), {}).passed is False


def test_unknown_checker_fails_cleanly():
    result = run_checker("does_not_exist", _traj(), {})
    assert result.passed is False
    assert "unknown checker" in result.explanation


def test_bad_checker_args_fail_cleanly_instead_of_raising():
    result = run_checker("regex_present", _traj(), {"not_a_real_arg": "x"})
    assert result.passed is False
    assert "bad checker_args" in result.explanation
