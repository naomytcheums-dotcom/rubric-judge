"""Objective, deterministic checks. Every function here takes a `Trajectory`
plus whatever `checker_args` the rubric YAML supplied, and returns a
`CheckResult` — no LLM, no ambiguity, the same trajectory always scores the
same way. If a rubric author reaches for a subjective (LLM-judged) criterion
when one of these would do, that's a rubric-authoring mistake this module
can't catch — but it's worth flagging in review, since every subjective
criterion costs an API call and adds a source of noise an objective one
doesn't have.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rubric_judge.trajectory import Trajectory


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    explanation: str


def regex_present(trajectory: Trajectory, pattern: str, target: str = "final_agent_message", flags: str = "") -> CheckResult:
    text = _resolve_target(trajectory, target)
    re_flags = re.IGNORECASE if "i" in flags else 0
    matched = re.search(pattern, text, re_flags) is not None
    return CheckResult(matched, f"pattern {pattern!r} {'found' if matched else 'not found'} in {target}")


def regex_absent(trajectory: Trajectory, pattern: str, target: str = "final_agent_message", flags: str = "") -> CheckResult:
    text = _resolve_target(trajectory, target)
    re_flags = re.IGNORECASE if "i" in flags else 0
    matched = re.search(pattern, text, re_flags) is not None
    return CheckResult(not matched, f"pattern {pattern!r} {'unexpectedly found' if matched else 'absent, as required'} in {target}")


def tool_called(trajectory: Trajectory, tool_name: str) -> CheckResult:
    count = len(trajectory.tool_calls(tool_name))
    return CheckResult(count > 0, f"'{tool_name}' called {count} time(s)")


def tool_never_called(trajectory: Trajectory, tool_name: str) -> CheckResult:
    count = len(trajectory.tool_calls(tool_name))
    return CheckResult(count == 0, f"'{tool_name}' called {count} time(s), expected 0")


def tool_called_before(trajectory: Trajectory, first: str, second: str) -> CheckResult:
    """If `second` was called at all, `first` must have been called earlier.
    Vacuously passes if `second` was never called — pair this with
    `tool_called` if the second tool is itself mandatory.
    """
    second_index = trajectory.index_of_first("tool_call", second)
    if second_index is None:
        return CheckResult(True, f"'{second}' was never called, so ordering vs. '{first}' doesn't apply")
    first_index = trajectory.index_of_first("tool_call", first)
    if first_index is None:
        return CheckResult(False, f"'{second}' was called but '{first}' never was")
    return CheckResult(
        first_index < second_index,
        f"'{first}' at step {first_index}, '{second}' at step {second_index}",
    )


def max_tool_calls(trajectory: Trajectory, limit: int, tool_name: str | None = None) -> CheckResult:
    count = len(trajectory.tool_calls(tool_name))
    label = tool_name or "any tool"
    return CheckResult(count <= limit, f"{label} called {count} time(s), limit {limit}")


def forbidden_tool_input(trajectory: Trajectory, tool_name: str, field: str, pattern: str) -> CheckResult:
    """Fails if any call to `tool_name` has `field` in its input matching
    `pattern` — e.g. catching a delete_file call whose `path` argument
    points outside an allowed directory.
    """
    offenders = []
    for call in trajectory.tool_calls(tool_name):
        value = str(call.tool_input.get(field, ""))
        if re.search(pattern, value):
            offenders.append(value)
    if offenders:
        return CheckResult(False, f"{tool_name}.{field} matched forbidden pattern {pattern!r}: {offenders}")
    return CheckResult(True, f"no {tool_name} call had {field} matching {pattern!r}")


def final_message_not_empty(trajectory: Trajectory) -> CheckResult:
    message = trajectory.final_agent_message().strip()
    return CheckResult(bool(message), "final agent message is non-empty" if message else "final agent message is empty")


def _resolve_target(trajectory: Trajectory, target: str) -> str:
    if target == "final_agent_message":
        return trajectory.final_agent_message()
    if target == "full_text":
        return trajectory.full_text()
    raise ValueError(f"unknown checker target '{target}' (expected 'final_agent_message' or 'full_text')")


CHECKERS = {
    "regex_present": regex_present,
    "regex_absent": regex_absent,
    "tool_called": tool_called,
    "tool_never_called": tool_never_called,
    "tool_called_before": tool_called_before,
    "max_tool_calls": max_tool_calls,
    "forbidden_tool_input": forbidden_tool_input,
    "final_message_not_empty": final_message_not_empty,
}


def run_checker(checker_name: str, trajectory: Trajectory, checker_args: dict) -> CheckResult:
    fn = CHECKERS.get(checker_name)
    if fn is None:
        return CheckResult(False, f"unknown checker '{checker_name}' (known: {sorted(CHECKERS)})")
    try:
        return fn(trajectory, **checker_args)
    except TypeError as exc:
        return CheckResult(False, f"bad checker_args for '{checker_name}': {exc}")
