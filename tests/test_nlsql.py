import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nlsql
from nlsql import CANNED, guard

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def con():
    return nlsql.connect()


@pytest.mark.parametrize("sql", [
    "SELECT * FROM dim_county",
    "select county_name from dim_county;",
    "WITH a AS (SELECT fips FROM dim_county) SELECT * FROM a",
    "SELECT extract(year FROM date) FROM fact_aqi_daily",
    "SELECT 1 -- DROP TABLE x",
    "SELECT 'drop table x' AS s",
    "SELECT c.county_name FROM dim_county c JOIN v_county_year v USING (fips)",
])
def test_guard_accepts(sql):
    ok, out = guard(sql)
    assert ok, out


@pytest.mark.parametrize("sql", [
    "DROP TABLE dim_county",
    "UPDATE dim_county SET population = 1",
    "DELETE FROM dim_county",
    "INSERT INTO dim_county VALUES (1)",
    "SELECT 1; SELECT 2",
    "SELECT 1; DROP TABLE x",
    "SELECT 1 /* hi */; DROP TABLE x",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM '/etc/passwd'",
    "SELECT * FROM dim_county, read_text('/etc/passwd')",
    "ATTACH 'x.db'",
    "COPY dim_county TO 'x.csv'",
    "PRAGMA database_list",
    "SELECT * FROM secrets",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM duckdb_tables()",
    "SET enable_external_access = true",
    "",
])
def test_guard_blocks(sql):
    ok, why = guard(sql)
    assert not ok and why


def test_limit_enforced():
    ok, out = guard("SELECT * FROM fact_aqi_daily LIMIT 100000")
    assert ok and out.endswith(f"LIMIT {nlsql.ROW_LIMIT}")
    assert len(nlsql.execute(nlsql.connect(), "SELECT * FROM fact_aqi_daily LIMIT 100000")) == nlsql.ROW_LIMIT


def test_canned_count_and_required():
    assert len(CANNED) >= 8
    text = " ".join(c["q"] for c in CANNED)
    for needle in ["AQI above 100 in 2023", "hot days", "asthma", "COPD", "Suffolk", "rolling", "no AQI", "county-day vs county-year"]:
        assert needle in text


@pytest.mark.parametrize("c", CANNED, ids=[c["q"][:40] for c in CANNED])
def test_canned_executes(con, c):
    ok, why = guard(c["sql"])
    assert ok, why
    df = nlsql.execute(con, c["sql"])
    assert len(df) >= 1  # every canned question has a legitimately non-empty answer in this data


def test_canned_nantucket_has_no_aqi(con):
    df = nlsql.execute(con, next(c for c in CANNED if "no AQI" in c["q"])["sql"])
    assert list(df.county_name) == ["Nantucket"]


@pytest.mark.parametrize("text,expect", [
    ("which counties had the most unhealthy air days in 2023", "AQI above 100"),
    ("top five hottest counties 2022 by hot days", "Top 5 counties by hot days"),
    ("average asthma rate by county 2023", "asthma prevalence"),
    ("does heat correlate with COPD?", "hot days and COPD"),
    ("which counties lack air quality monitors", "no AQI monitoring"),
    ("what is the grain of each table", "county-day vs county-year"),
])
def test_fallback_matching(con, monkeypatch, text, expect):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = nlsql.run_question(con, text)
    assert r["error"] is None and r["df"] is not None and len(r["df"]) >= 1
    assert expect in r["notes"][0]
    assert r["mode"].startswith("Built-in example questions only")


def test_fallback_rejects_unrelated(con, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = nlsql.run_question(con, "what is the population of France")
    assert r["df"] is None and r["sql"] is None and "example questions only" in r["error"]


def test_grain_note_and_mix_warning(con):
    note, mixed = nlsql.grain_note(con, "SELECT * FROM fact_aqi_daily a JOIN fact_outcome_county_year o USING (fips)")
    assert "fact_aqi_daily (county-day)" in note and mixed
    assert not nlsql.grain_note(con, "SELECT * FROM v_county_year")[1]


def test_schema_context(con):
    ctx = nlsql.get_schema_context(con)
    assert "fact_exposure_county_year(" in ctx and "not ED visits" in ctx and "caveat" in ctx
