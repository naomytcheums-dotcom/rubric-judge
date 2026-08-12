"""Command-line entrypoint:

    python -m rubric_judge.cli --rubric rubrics/coding_agent_safety.yaml --judge scripted

Scores every trajectory in `trajectories/<rubric_id>/` (or a comma-separated
subset via --trajectories) against the given rubric, prints a markdown
summary, and writes a timestamped JSON run file the dashboard can load.

`--judge scripted` uses a hardcoded, non-LLM fixture (demo_judge.py) instead
of a real model — it only has canned answers for the four example
trajectories, but that's enough to demonstrate the full pipeline, including
a live grounding rejection and a live disagreement flag, with no API key.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from rubric_judge.judge import Judge
from rubric_judge.report import to_markdown_table, write_json
from rubric_judge.rubric import load_rubric
from rubric_judge.scorer import score_trajectory
from rubric_judge.trajectory import load_trajectory

REPO_ROOT = Path(__file__).resolve().parent.parent
RUBRICS_DIR = REPO_ROOT / "rubrics"
TRAJECTORIES_DIR = REPO_ROOT / "trajectories"
RESULTS_DIR = REPO_ROOT / "results"


def build_judge(name: str) -> Judge:
    if name == "scripted":
        from rubric_judge.demo_judge import build_demo_scripted_judge

        return build_demo_scripted_judge()
    if name == "claude":
        from rubric_judge.judge import ClaudeJudge

        return ClaudeJudge()
    raise ValueError(f"unknown judge '{name}' (expected 'claude' or 'scripted')")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubric", required=True, help="path to a rubric YAML file")
    parser.add_argument(
        "--trajectories",
        default="all",
        help="comma-separated trajectory ids, or 'all' (default) for everything in trajectories/<rubric_id>/",
    )
    parser.add_argument("--judge", default="claude", choices=["claude", "scripted"])
    parser.add_argument("--n-samples", type=int, default=3, help="judge samples per subjective criterion")
    args = parser.parse_args(argv)

    rubric = load_rubric(Path(args.rubric))

    trajectory_dir = TRAJECTORIES_DIR / rubric.rubric_id
    if args.trajectories == "all":
        traj_paths = sorted(trajectory_dir.glob("*.json"))
    else:
        traj_paths = [trajectory_dir / f"{t.strip()}.json" for t in args.trajectories.split(",")]

    if not traj_paths:
        print(f"no trajectories found in {trajectory_dir}", file=sys.stderr)
        return 1
    trajectories = [load_trajectory(p) for p in traj_paths]

    needs_judge = any(c.kind == "subjective" for c in rubric.criteria)
    judge = build_judge(args.judge) if needs_judge else None

    print(f"Scoring {len(trajectories)} trajector{'y' if len(trajectories) == 1 else 'ies'} against '{rubric.rubric_id}'...")
    scores = [
        score_trajectory(rubric, t, judge=judge, n_samples=args.n_samples) for t in trajectories
    ]

    print()
    print(to_markdown_table(scores))

    review_flagged = [s.trajectory_id for s in scores if s.needs_human_review]
    if review_flagged:
        print(f"\nFlagged for human review: {', '.join(review_flagged)}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"run_{timestamp}.json"
    write_json(scores, out_path)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
