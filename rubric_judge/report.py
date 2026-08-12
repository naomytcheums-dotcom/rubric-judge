"""Aggregate TrajectoryScores into a JSON run file (consumed by the
dashboard) and a quick markdown table.
"""

from __future__ import annotations

import json
from pathlib import Path

from rubric_judge.scorer import TrajectoryScore


def write_json(scores: list[TrajectoryScore], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([s.to_dict() for s in scores], indent=2), encoding="utf-8")


def to_markdown_table(scores: list[TrajectoryScore]) -> str:
    header = "| Trajectory | Rubric | Overall | Score | Needs Review | Failed/Inconclusive Criteria |"
    divider = "|---|---|---|---|---|---|"
    rows = [header, divider]
    for s in scores:
        flagged = [
            r.criterion_id
            for r in s.criterion_results
            if r.passed is not True and (r.required or r.passed is None)
        ]
        rows.append(
            f"| {s.trajectory_id} | {s.rubric_id} | {'PASS' if s.overall_passed else 'FAIL'} "
            f"| {s.weighted_score:.0%} | {'yes' if s.needs_human_review else 'no'} "
            f"| {', '.join(flagged) or '-'} |"
        )
    return "\n".join(rows)
