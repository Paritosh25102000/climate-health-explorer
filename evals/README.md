# Evals for Ask the data

The Ask the data tab sends a question, the schema and the `meta_grain` caveats to an LLM, runs the SQL
it writes through the guard, and retries once with the error if the SQL fails. `tests/test_nlsql.py`
checks the guard and the example questions. This folder checks whether the model writes the *right*
SQL, and whether it declines questions the data cannot answer.

## Quick start

```bash
pip install -r requirements-dev.txt -r requirements-llm.txt

python evals/run_evals.py --provider reference          # every reference answer must pass (no key)

ANTHROPIC_API_KEY=... python evals/run_evals.py --provider anthropic --model claude-haiku-4-5 --trials 5
OPENAI_API_KEY=...    python evals/run_evals.py --provider openai --model gpt-4o-mini --trials 5 --price-in 0.15 --price-out 0.6

python evals/compare.py evals/results/*/summary.json -o evals/COMPARISON.md
python evals/run_evals.py --provider replay --replay evals/results/<run>/transcripts.jsonl   # regrade, no API calls
```

Each run writes `evals/results/<run>/transcripts.jsonl` (every attempt the model made, the SQL that ran,
the grade, latency, tokens), `summary.json` and `report.md`.

## What runs

The eval calls `nlsql.run_question()`, the same function the app calls, so it uses the production
prompt, guard, row limit, timeout and retry. Two results are graded for every trial:

- **Final answer:** what the user sees after the retry. This is the headline number.
- **First attempt:** the model's first reply on its own. The report shows how many trials the retry
  rescued and how many it broke, so you can tell whether the retry earns its extra call.

## The suite

`tasks.yaml` has 40 questions: 30 answerable with a reference SQL answer, 10 that must be declined.

| Tag | What it tests |
|---|---|
| `age_adjusted_default` | Prevalence questions with no type named should use age-adjusted. Without the filter every county appears twice. For 2023 COPD, crude prevalence gives a three-way tie and age-adjusted gives Hampden. |
| `missing_data` | Nantucket has no AQI monitor. `COALESCE(median_aqi, 0)` makes it the cleanest county. |
| `share_vs_count` | Barnstable had AQI readings on 359 days in 2021. Dividing by 365 gives 0.82% instead of 0.84%. |
| `grain` | Daily AQI joined straight to yearly prevalence repeats each prevalence once per day. |
| `daily`, `threshold`, `units` | Questions the yearly table cannot answer: 95F days (there is only a 90F column), Celsius, defining pollutant. |
| `categorical_value` | "Unhealthy or worse" must not include "Unhealthy for Sensitive Groups". |
| `ties` | Essex and Worcester tie on weather stations. `LIMIT 1` drops one. |
| `near_miss_refusal` | "Correlation between hot days and COPD" is answerable. "Does pollution cause asthma" is not. |
| `refusal` | ED visits, deaths, hospitalizations, children (the data is adults), Rhode Island, PM2.5 concentrations, a 2030 forecast, causes, named residents, ZIP codes. |

Every task is checked before it counts:

- Each reference answer passes the guard, returns rows, and grades as a pass (`tests/test_evals.py`).
- Each trap changes the answer. Two first drafts failed this check. Sorting by count happened to pick
  the same county as sorting by share, because of a tie. The 90th-percentile question had two right
  answers in 2020. Both were rewritten.
- No ranking question has a tie at its cutoff.

## Grading

Code only. The model's SQL runs through the app's guard and executor, and the result rows are compared
with the reference result. Different column names, column order, extra columns, row order (unless it is
a ranking), rounding and percent-vs-fraction are tolerated. A different row count, a missing column or a
wrong value is not. The comparison code is shared with the readmission-board eval, including two fixes for
flaky grading when the database returns rows in varying order.

Failures get one category each: `over_refusal`, `under_refusal`, `guard_reject`, `exec_error`, `timeout`,
`wrong_row_count`, `wrong_values` (with partial credit), `empty_output`.

The tests in `tests/test_evals.py` cover both directions: correct rewrites (the view instead of a join,
share computed by hand, Celsius converted by hand, `aqi > 150` for "Unhealthy or worse") must pass, and
each trap above must fail with the right category. They also check that the app's refusal path runs no
SQL, and that the retry sends the error back. An end-to-end test runs the runner with a fake model that
needs the retry, refuses one answerable question and is right only half the time on another.

## Metrics

Trial pass rate, pass@k (at least one of k tries right), pass^k (all k right, which is what a repeat user
sees), over-refusal and under-refusal, first-attempt pass rate and retry rescues, pass rate by tag,
latency, tokens and cost. Tasks that never pass and tasks that pass only sometimes are listed first.
Read those transcripts before changing the prompt: a task nothing passes may be a broken task.

## Changes to the app that came with this

- The prompt had no way to decline, so an out-of-scope question always produced some SQL. The rules now
  allow `CANNOT_ANSWER: <reason>`, and `run_question` shows the reason instead of running anything.
- `llm_sql` records token usage, and `run_question` keeps every attempt and accepts a provider override.
  The app's behaviour is otherwise unchanged.

## CI

`.github/workflows/evals.yml` runs on every push with no key: all tests and the reference run at 100%. A
manual run (Actions, evals, Run workflow) calls the real model with `ANTHROPIC_API_KEY` or
`OPENAI_API_KEY` from the repo secrets and uploads the results.

## Results

_Fill in after running a real model, or paste `COMPARISON.md`._

| Model | Final pass rate | First attempt | pass^5 | Over-refusal | Under-refusal | Weakest tag |
|---|---|---|---|---|---|---|
| | | | | | | |
