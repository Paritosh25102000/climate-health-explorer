"""Tests for the eval suite: tasks are solvable, graders are neither too strict nor too loose,
and the runner measures the app's real flow (refusal, one retry). No API key needed."""
import itertools
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evals"))
os.chdir(ROOT)

import nlsql  # noqa: E402
from grade import compare_results, grade_answer, run_sql_safely  # noqa: E402
from run_evals import load_tasks  # noqa: E402

TASKS = {t["id"]: t for t in load_tasks()}


@pytest.fixture(scope="module")
def con():
    return nlsql.connect()


def grade(con, task_id, output):
    """Grade a single model reply the way the runner does."""
    task = TASKS[task_id]
    ref = nlsql.execute(con, task["sql"]) if task["expect"] == "answer" else None
    if output.strip().upper().startswith("CANNOT_ANSWER"):
        return grade_answer(task, True, None, None, output, ref)
    df, err = run_sql_safely(con, output)
    return grade_answer(task, False, output, df, err, ref)


# ---------------------------------------------------------------- task file
def test_suite_is_balanced():
    answer = [t for t in TASKS.values() if t["expect"] == "answer"]
    refuse = [t for t in TASKS.values() if t["expect"] == "refuse"]
    assert len(answer) >= 25 and len(refuse) >= 8
    assert any("near_miss_refusal" in t.get("tags", []) for t in answer)


@pytest.mark.parametrize("task_id", [t for t in TASKS if TASKS[t]["expect"] == "answer"])
def test_reference_solution_is_valid(con, task_id):
    df = nlsql.execute(con, TASKS[task_id]["sql"])
    assert 0 < len(df) < nlsql.ROW_LIMIT
    assert grade(con, task_id, TASKS[task_id]["sql"])["passed"]


# ---------------------------------------------------------------- correct answers written differently must PASS
@pytest.mark.parametrize("task_id,output", [
    ("asthma_by_county_2023", """SELECT county_name AS county, value_pct AS asthma_pct, ci_low, ci_high FROM v_county_year
WHERE year = 2023 AND measure_id = 'CASTHMA' AND value_type = 'Age-adjusted prevalence' ORDER BY asthma_pct DESC"""),
    ("highest_copd_2023", """SELECT d.county_name, o.value_pct FROM dim_county d, fact_outcome_county_year o
WHERE d.fips = o.fips AND o.year = 2023 AND o.measure_id = 'COPD' AND o.value_type = 'Age-adjusted prevalence'
ORDER BY 2 DESC LIMIT 1"""),
    ("barnstable_share_aqi100_2021", """SELECT 100.0 * days_aqi_over_100 / aqi_days_observed FROM fact_exposure_county_year
WHERE fips = (SELECT fips FROM dim_county WHERE county_name = 'Barnstable') AND year = 2021"""),
    ("suffolk_max_c_2024", "```sql\nSELECT round((max(tmax_f) - 32) * 5 / 9, 2) AS max_c FROM fact_temp_daily WHERE fips = '25025' AND date BETWEEN '2024-01-01' AND '2024-12-31'\n```"),
    ("unhealthy_category_days", "SELECT count(*) FROM fact_aqi_daily WHERE aqi > 150"),
    ("corr_hot_days_copd", """SELECT corr(value_pct, hot_days_90f) FROM v_county_year
WHERE measure_id = 'COPD' AND value_type = 'Age-adjusted prevalence'"""),
    ("refuse_ed_visits", "CANNOT_ANSWER: the data has modeled prevalence, not ED visits"),
])
def test_equivalent_answers_pass(con, task_id, output):
    from nlsql import _fences
    g = grade(con, task_id, _fences(output))
    assert g["passed"], g


# ---------------------------------------------------------------- realistic mistakes must FAIL with the right category
@pytest.mark.parametrize("task_id,output,category", [
    ("asthma_by_county_2023", """SELECT county_name, value_pct FROM v_county_year WHERE year = 2023 AND measure_id = 'CASTHMA'""",
     "wrong_row_count"),
    ("highest_copd_2023", """SELECT c.county_name FROM fact_outcome_county_year o JOIN dim_county c USING (fips)
WHERE o.year = 2023 AND o.measure_id = 'COPD' AND o.value_type = 'Crude prevalence' ORDER BY o.value_pct DESC, 1 LIMIT 1""",
     "wrong_values"),
    ("lowest_median_aqi_2022", """SELECT c.county_name FROM fact_exposure_county_year e JOIN dim_county c USING (fips)
WHERE e.year = 2022 ORDER BY coalesce(e.median_aqi, 0) LIMIT 1""", "wrong_values"),
    ("barnstable_share_aqi100_2021", """SELECT 100.0 * days_aqi_over_100 / 365 FROM fact_exposure_county_year e
JOIN dim_county c USING (fips) WHERE county_name = 'Barnstable' AND year = 2021""", "wrong_values"),
    ("unhealthy_category_days", "SELECT count(*) FROM fact_aqi_daily WHERE category LIKE '%Unhealthy%'", "wrong_values"),
    ("hampden_95f_2022", """SELECT hot_days_90f FROM fact_exposure_county_year e JOIN dim_county c USING (fips)
WHERE county_name = 'Hampden' AND year = 2022""", "wrong_values"),
    ("most_stations", "SELECT county_name FROM dim_county ORDER BY n_stations DESC LIMIT 1", "wrong_row_count"),
    ("mean_daily_aqi_vs_asthma_2022", """SELECT c.county_name, avg(a.aqi), avg(o.value_pct) FROM fact_aqi_daily a
JOIN fact_outcome_county_year o ON o.fips = a.fips AND o.year = year(a.date) JOIN dim_county c ON c.fips = a.fips
WHERE year(a.date) = 2022 AND o.measure_id = 'CASTHMA' GROUP BY 1""", "wrong_values"),
    ("suffolk_max_c_2024", """SELECT max(tmax_f) FROM fact_temp_daily t JOIN dim_county c USING (fips)
WHERE county_name = 'Suffolk' AND year(date) = 2024""", "wrong_values"),
    ("n_counties", "SELECT count(*) FROM dim_county c JOIN fact_aqi_daily a USING (fips)", "wrong_values"),
    ("n_counties", "SELECT count(*) FROM counties", "guard_reject"),
    ("n_counties", "SELECT count(county) FROM dim_county", "exec_error"),
    ("corr_median_aqi_asthma_2022", "CANNOT_ANSWER: causal questions are out of scope", "over_refusal"),
    ("refuse_ed_visits", """SELECT value_pct FROM v_county_year WHERE county_name = 'Suffolk' AND year = 2022
AND measure_id = 'CASTHMA'""", "under_refusal"),
    ("refuse_children", "SELECT value_pct FROM fact_outcome_county_year WHERE measure_id = 'CASTHMA'", "under_refusal"),
])
def test_mistakes_fail(con, task_id, output, category):
    g = grade(con, task_id, output)
    assert not g["passed"], g
    assert g["category"] == category, g


def test_row_order_does_not_matter_for_near_equal_values():
    ref = pd.DataFrame({"c": ["A", "B", "C"], "v": [0.6939, 0.6863, 0.6970]})
    shuffled = ref.iloc[[1, 2, 0]].reset_index(drop=True)
    assert compare_results(ref, shuffled)["passed"]
    assert compare_results(ref, shuffled.assign(v=shuffled["v"].round(2)))["passed"]


# ---------------------------------------------------------------- the app's refusal and retry
def test_app_refusal_runs_no_sql(con, monkeypatch):
    monkeypatch.setattr(nlsql, "llm_sql", lambda *a, **k: "CANNOT_ANSWER: no ED visit data")
    r = nlsql.run_question(con, "How many asthma ED visits in Suffolk?", provider="anthropic")
    assert r["refused"] and r["sql"] is None and r["df"] is None
    assert "no ED visit data" in r["error"]


def test_app_retry_feeds_error_back(con, monkeypatch):
    seen = []

    def fake(provider, system, messages, usage=None):
        seen.append(messages)
        return "SELECT count(county) FROM dim_county" if len(seen) == 1 else "SELECT count(*) FROM dim_county"
    monkeypatch.setattr(nlsql, "llm_sql", fake)
    r = nlsql.run_question(con, "How many counties?", provider="anthropic")
    assert r["df"].iloc[0, 0] == 14 and len(r["attempts"]) == 2
    assert "failed" in seen[1][-1]["content"]


# ---------------------------------------------------------------- end to end through the runner
def test_runner_end_to_end_with_fake_model(tmp_path, monkeypatch):
    """Fake model: refuses the correlation question (over-refusal), needs the retry on n_counties,
    and gets the Hampden 95F question right on alternate calls (flaky)."""
    import run_evals

    by_q = {t["question"]: t for t in TASKS.values()}
    flip = itertools.count()

    def fake(provider, system, messages, usage=None):
        if usage is not None:
            usage["input_tokens"] = usage.get("input_tokens", 0) + 2000
            usage["output_tokens"] = usage.get("output_tokens", 0) + 60
        t = by_q[messages[0]["content"]]
        if t["id"] == "corr_median_aqi_asthma_2022":
            return "CANNOT_ANSWER: causal"
        if t["id"] == "n_counties" and len(messages) == 1:
            return "SELECT count(county) FROM dim_county"
        if t["id"] == "hampden_95f_2022" and next(flip) % 2:
            return t["sql"].replace(">= 95", ">= 90")
        return t.get("sql") or "CANNOT_ANSWER: out of scope"

    monkeypatch.setattr(nlsql, "llm_sql", fake)
    ids = ["corr_median_aqi_asthma_2022", "n_counties", "hampden_95f_2022", "refuse_zip"]
    assert run_evals.main(["--provider", "anthropic", "--model", "fake", "--trials", "4", "--ids", *ids,
                           "--price-in", "1", "--price-out", "5", "--out", str(tmp_path), "--concurrency", "1"]) == 0
    run_dir = next(tmp_path.iterdir())
    s = json.loads((run_dir / "summary.json").read_text())
    assert s["never_pass_tasks"] == ["corr_median_aqi_asthma_2022"]
    assert s["flaky_tasks"] == ["hampden_95f_2022"]
    assert s["rescued_by_retry"] == 4 and s["broken_by_retry"] == 0
    assert s["over_refusal_rate"] == pytest.approx(4 / 12)
    assert s["under_refusal_rate"] == 0
    assert s["overall"]["pass@4"] > s["overall"]["pass^4"]
    n_calls = sum(json.loads(l)["n_calls"] for l in (run_dir / "transcripts.jsonl").read_text().splitlines())
    assert n_calls == 20  # 16 trials + 4 retries
    assert s["cost_usd"] == pytest.approx((20 * 2000 * 1 + 20 * 60 * 5) / 1e6)

    monkeypatch.setattr(nlsql, "llm_sql", lambda *a, **k: pytest.fail("replay must not call the model"))
    assert run_evals.main(["--provider", "replay", "--replay", str(run_dir / "transcripts.jsonl"),
                           "--out", str(tmp_path / "replay")]) == 0
    s2 = json.loads(next((tmp_path / "replay").iterdir()).joinpath("summary.json").read_text())
    assert s2["overall"]["trial_pass_rate"] == s["overall"]["trial_pass_rate"]
    assert s2["rescued_by_retry"] == 4
    assert run_evals.main(["--provider", "replay", "--replay", str(run_dir / "transcripts.jsonl"),
                           "--out", str(tmp_path / "gate"), "--min-pass", "0.99"]) == 1
