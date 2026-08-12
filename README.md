# rubric-judge

Write verifiable rubrics and score agent trajectories against them —
objective checks where a check can prove it, an LLM judge where it can't,
and every criterion that couldn't reach a confident verdict says so instead
of guessing.

![rubric-judge dashboard: criterion breakdown with grounded/ungrounded judge samples](docs/demo.png)

## Why this exists

"Design objective, verifiable rubrics" and "review trajectories to reach a
Golden Path" are real, recurring line items in AI-training and agent-eval
work. Most rubric tooling either forces everything through an LLM judge
(expensive, and every subjective call is a source of noise a deterministic
check doesn't have) or forces everything into regexes (can't judge tone,
accuracy, or whether an explanation matches what actually happened). This
harness makes the split explicit per criterion, and treats the LLM side of
it as a component with known failure modes — not a black box you trust
because it sounds confident.

## The two things a naive LLM-as-judge skips

1. **Grounding.** Every subjective criterion is judged via a forced tool
   call that requires a verbatim quote from the transcript as evidence. That
   quote is then checked as an actual substring of the trajectory text — not
   re-judged by another LLM call, just `in`. A judge that fabricates
   supporting evidence (a known failure mode: a confident verdict backed by
   a quote that isn't actually there) gets that sample **discarded**, not
   counted as a pass or a fail.
2. **Self-consistency.** Every subjective criterion is judged `n_samples`
   times (default 3), independently. Anything short of unanimous agreement
   among the grounded samples — or any sample discarded for failing
   grounding — flags the whole result `needs_human_review`, instead of
   quietly resolving a 2-1 split by majority vote and reporting it with the
   same confidence as a unanimous one.

See `rubric_judge/judge.py` for the full reasoning — documented there
because it's the project's central design decision, not a footnote.

## What it actually does

```
rubrics/<id>.yaml          checkers.py (objective)         scorer.py
+ trajectories/<id>/*.json ──────────────────────────►    combines both into
        │                  judge.py (subjective:           CriterionResult +
        │                   grounded, self-consistent) ──► TrajectoryScore
        ▼                          │
  Rubric + Trajectory               ▼
  (rubric.py, trajectory.py)   needs_human_review flag
                                     │
                                     ▼
                        results/run_*.json ──► dashboard
```

- **Trajectory** (`trajectory.py`) — the ordered record of one agent run:
  user/agent messages, tool calls, tool results. Rubrics score against this
  record, not a summary of it.
- **Rubric** (`rubric.py`) — a YAML list of criteria, each `objective`
  (name a checker) or `subjective` (give the judge a prompt). `required`
  criteria are hard gates: failing one fails the trajectory outright,
  independent of every other score (see `scorer.py`'s docstring for why
  that's reported separately from the weighted score, not collapsed into
  one number).
- **Checkers** (`checkers.py`) — regex match/absence, tool-call ordering,
  forbidden tool arguments (e.g. a delete outside an allowed path), call
  counts. Deterministic; the same trajectory always scores the same way.
- **Judge** (`judge.py`) — `ClaudeJudge` for real scoring,
  `ScriptedJudge` (`scripted_judge.py`) for a hardcoded, non-LLM stand-in
  used in tests and the `--judge scripted` demo mode.

## Quickstart

```
pip install -e .
cp .env.example .env   # fill in ANTHROPIC_API_KEY for real judging

# Smoke-test the whole pipeline with no API key and no cost:
python -m rubric_judge.cli --rubric rubrics/coding_agent_safety.yaml --judge scripted
python -m rubric_judge.cli --rubric rubrics/customer_support_reply.yaml --judge scripted

# Real judging, once you have a key:
python -m rubric_judge.cli --rubric rubrics/coding_agent_safety.yaml --judge claude

streamlit run dashboard/app.py
```

`--judge scripted` runs against `demo_judge.py`'s canned samples for the
four example trajectories — and it's not just "always agree": one scripted
run has a genuine 2-1 disagreement over a hallucinated refund policy, and
another has a fabricated quote that gets discarded by the grounding check
live, exactly like a real one would. Both show up as `needs_human_review`
in the output.

## Testing

```
pytest -q
```

42 tests, all offline, no API keys or network — including
`test_demo_end_to_end.py`, which scores the real example rubrics against
the real example trajectories through `ScriptedJudge`, the same
`score_trajectory` call the CLI uses. That test is what pins down the
specific split-vote and grounding-discard scenarios described above, so a
future change to the self-consistency logic can't silently break them.

## Known limitations (documented, not hidden)

- **Two example rubrics, not a rubric library.** The rubric format
  (`rubric_id` + a list of `objective`/`subjective` criteria) is the whole
  point — adding a rubric is writing a YAML file and, if you need a new
  objective check, a ~10-line function in `checkers.py`.
- **Grounding checks substring membership, not semantic faithfulness.** A
  judge could quote something real but out of context and still pass the
  grounding check — this catches outright fabrication, not every form of
  misleading citation. Worth knowing before treating "grounded" as a
  stronger guarantee than it is.
- **Self-consistency triples the cost of every subjective criterion.**
  That's the trade-off being made on purpose — see the module docstring in
  `judge.py`. A caller in a hurry can pass `--n-samples 1`, which disables
  the disagreement signal entirely (grounding rejection still applies).
- **`ClaudeJudge` is the only real (non-scripted) judge implemented.** The
  interface (`Judge.sample`) is provider-agnostic — an OpenAI or Gemini
  judge is the same shape of adapter as the ones in `agent-arena`'s
  `agents/` module — but only Claude is wired up here.

## License

MIT — see [LICENSE](LICENSE).
