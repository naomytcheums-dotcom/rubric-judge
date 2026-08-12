"""Streamlit dashboard: load a run's JSON results and inspect it.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

st.set_page_config(page_title="rubric-judge", page_icon="⚖️", layout="wide")


def list_run_files() -> list[Path]:
    return sorted(RESULTS_DIR.glob("run_*.json"), reverse=True)


def load_run(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


st.title("⚖️ rubric-judge")
st.caption(
    "Objective checks where a check can prove it, an LLM judge (grounded, "
    "self-consistent) where it can't — and every criterion that couldn't "
    "reach a confident verdict says so instead of guessing."
)

run_files = list_run_files()
if not run_files:
    st.warning(
        f"No run files found in `{RESULTS_DIR.relative_to(REPO_ROOT)}/`. "
        "Run `python -m rubric_judge.cli --rubric rubrics/<name>.yaml --judge scripted` first."
    )
    st.stop()

selected = st.selectbox("Run", run_files, format_func=lambda p: p.stem.removeprefix("run_"))
scores = load_run(selected)

# -- top-line summary ---------------------------------------------------------

overview = pd.DataFrame(
    [
        {
            "trajectory_id": s["trajectory_id"],
            "rubric_id": s["rubric_id"],
            "overall_passed": s["overall_passed"],
            "weighted_score": s["weighted_score"],
            "needs_human_review": s["needs_human_review"],
        }
        for s in scores
    ]
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Trajectories scored", len(overview))
with col2:
    st.metric("Overall pass rate", f"{overview['overall_passed'].mean() * 100:.0f}%")
with col3:
    st.metric("Flagged for human review", int(overview["needs_human_review"].sum()))

st.subheader("Every trajectory")
display = overview.copy()
display["weighted_score"] = (display["weighted_score"] * 100).round(0).astype(int).astype(str) + "%"
st.dataframe(display, use_container_width=True, hide_index=True)

# -- per-trajectory drill-down -------------------------------------------------

st.subheader("Criterion breakdown")
trajectory_id = st.selectbox("Trajectory", [s["trajectory_id"] for s in scores])
score = next(s for s in scores if s["trajectory_id"] == trajectory_id)

if score["needs_human_review"]:
    st.warning(
        "This trajectory has at least one criterion that couldn't reach a "
        "confident verdict — see below for which, and why."
    )

for result in score["criterion_results"]:
    verdict = "PASS" if result["passed"] is True else ("FAIL" if result["passed"] is False else "INCONCLUSIVE")
    icon = {"PASS": "✅", "FAIL": "❌", "INCONCLUSIVE": "❓"}[verdict]
    required_tag = " (required)" if result["required"] else ""
    review_tag = " ⚠️ needs review" if result["needs_human_review"] else ""

    with st.expander(f"{icon} {result['criterion_id']}{required_tag}{review_tag} — {verdict}"):
        st.write(f"**Kind:** {result['kind']}  |  **Weight:** {result['weight']}")
        st.write(result["explanation"])

        if result["samples"]:
            st.write("**Judge samples:**")
            for i, sample in enumerate(result["samples"], start=1):
                grounded_tag = "grounded" if sample["grounded"] else "**UNGROUNDED — discarded from vote**"
                sample_verdict = "pass" if sample["passed"] else "fail"
                st.markdown(
                    f"{i}. `{sample_verdict}` ({grounded_tag}) — *\"{sample['quoted_evidence']}\"*\n"
                    f"   \n   {sample['rationale']}"
                )
