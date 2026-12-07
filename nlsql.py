"""Natural-language to SQL for the climate-health DuckDB: LLM path, SQL guard, canned questions."""
import difflib, os, re, threading
import duckdb
import pandas as pd

DB = "data/climate_health.duckdb"
TABLES = {"dim_county", "fact_aqi_daily", "fact_temp_daily", "fact_exposure_county_year",
          "fact_outcome_county_year", "meta_grain", "v_county_year"}
ROW_LIMIT, TIMEOUT_S = 500, 10
FORBIDDEN = ("insert update delete drop alter create attach detach copy export import install load pragma call "
             "set truncate replace merge grant vacuum checkpoint glob httpfs").split()
NO_MODE = "Built-in example questions only"


def connect(path=DB):
    return duckdb.connect(path, read_only=True, config={"enable_external_access": False})


# ---------------- guard ----------------
def _strip(sql):
    """Remove comments, then blank out string literals."""
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return sql


def _blank_strings(sql):
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def tables_in(sql):
    """Names after FROM/JOIN (loose), lowercased, minus CTE names."""
    s = _blank_strings(_strip(sql)).lower()
    s = re.sub(r"extract\s*\(\s*\w+\s+from", "extract(x,", s)
    s = re.sub(r"distinct\s+from", "distinct_from", s)
    ctes = set(re.findall(r"(\w+)\s+as\s*\(", s))
    names = [n.strip('"') for n in re.findall(r'\b(?:from|join)\s+([\w."]+)', s)]
    return {n for n in names if n not in ctes}


def guard(sql):
    """Return (True, limited_sql) or (False, reason)."""
    s = _strip(sql).strip()
    s = re.sub(r"[;\s]+$", "", s)
    plain = _blank_strings(s)
    if ";" in plain:
        return False, "Only a single statement is allowed."
    low = plain.lower()
    if not re.match(r"(select|with)\b", low):
        return False, "Only SELECT queries are allowed."
    for w in FORBIDDEN:
        if re.search(rf"\b{w}\b", low):
            return False, f"Keyword not allowed: {w}"
    if re.search(r"\b(read_\w*|duckdb_\w*|pg_\w*|information_schema|sqlite_\w*)", low):
        return False, "File, system and catalog functions are not allowed."
    if re.search(r"\b(from|join)\s*['\"]?[\w./-]*\.(csv|parquet|json|db|duckdb)\b", s.lower()) or \
            re.search(r"\b(from|join)\s+'", _strip(sql).lower()):
        return False, "Reading files is not allowed."
    if re.search(r"\b(from|join)\s+[\w.\"]+\s*\(", low):
        return False, "Table functions are not allowed."
    unknown = tables_in(s) - TABLES
    if unknown:
        return False, f"Unknown table(s): {', '.join(sorted(unknown))}"
    return True, f"SELECT * FROM ({s}) LIMIT {ROW_LIMIT}"


# ---------------- execution ----------------
def execute(con, sql, timeout=TIMEOUT_S):
    """Run guarded SQL on a cursor in a thread; interrupt on timeout. Returns DataFrame or raises."""
    ok, out = guard(sql)
    if not ok:
        raise ValueError(out)
    cur, box = con.cursor(), {}

    def work():
        try:
            box["df"] = cur.execute(out).df()
        except Exception as e:  # reported to caller
            box["err"] = e
    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        cur.interrupt()
        t.join(2)
        raise TimeoutError(f"Query exceeded {timeout}s and was cancelled.")
    if "err" in box:
        raise box["err"]
    return box["df"]


def grain_note(con, sql):
    """(note, mixes_grains) from meta_grain for the tables the SQL references."""
    used = sorted(tables_in(sql) & TABLES)
    g = dict(con.cursor().execute("SELECT object_name, grain FROM meta_grain WHERE object_type IN ('table','view')").fetchall())
    note = "Tables used: " + ", ".join(f"{t} ({g.get(t, '?')})" for t in used) if used else ""
    grains = {g.get(t) for t in used}
    return note, {"county-day", "county-year"} <= grains


# ---------------- LLM ----------------
RULES = """Rules:
- Write DuckDB SQL. Return ONLY a single SELECT statement (WITH allowed), no prose, no markdown.
- Outcomes are county-year only. Never join daily tables to outcomes by date or year without first aggregating to county-year.
- The outcome is modeled adult prevalence (CDC PLACES), not ED visits. Do not call it visits or cases.
- Prefer fact_exposure_county_year or v_county_year for exposure-vs-outcome comparisons.
- Join to dim_county on fips to get county_name.
- measure_id is 'CASTHMA' or 'COPD'; value_type is 'Age-adjusted prevalence' or 'Crude prevalence' (default to age-adjusted).
- Nulls mean no data. Never treat them as zero.
- If the question cannot be answered from these tables (for example ED visits, hospitalizations, deaths,
  individual people, places outside Massachusetts, pollutant concentrations, forecasts, or what causes what),
  return exactly: CANNOT_ANSWER: <short reason>"""


def get_schema_context(con):
    cur, parts = con.cursor(), []
    for (t,) in cur.execute("SELECT table_name FROM information_schema.tables ORDER BY 1").fetchall():
        cols = ", ".join(f"{c[0]} {c[1]}" for c in cur.execute(f"DESCRIBE {t}").fetchall())
        parts.append(f"{t}({cols})")
    meta = cur.execute("SELECT * FROM meta_grain").df().to_csv(index=False)
    return "Schema:\n" + "\n".join(parts) + "\n\nmeta_grain rows (grain and caveats):\n" + meta + "\n" + RULES


def get_provider():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


def _fences(text):
    text = text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


def llm_sql(provider, system, messages, usage=None):
    """messages: list of {role, content}. Returns SQL text (or a CANNOT_ANSWER line).

    usage, if given, is a dict that gets input_tokens/output_tokens added to it (used by evals/).
    """
    if provider == "anthropic":
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model=os.environ.get("NL_MODEL", "claude-haiku-4-5"), max_tokens=700, temperature=0,
            system=system, messages=messages)
        if usage is not None:
            usage["input_tokens"] = usage.get("input_tokens", 0) + r.usage.input_tokens
            usage["output_tokens"] = usage.get("output_tokens", 0) + r.usage.output_tokens
        return _fences(r.content[0].text)
    import openai
    r = openai.OpenAI().chat.completions.create(
        model=os.environ.get("NL_MODEL", "gpt-4o-mini"), max_tokens=700, temperature=0,
        messages=[{"role": "system", "content": system}] + messages)
    if usage is not None and r.usage:
        usage["input_tokens"] = usage.get("input_tokens", 0) + r.usage.prompt_tokens
        usage["output_tokens"] = usage.get("output_tokens", 0) + r.usage.completion_tokens
    return _fences(r.choices[0].message.content)


REFUSAL = "CANNOT_ANSWER"


# ---------------- canned questions ----------------
_FILT = "measure_id = '{m}' AND value_type = 'Age-adjusted prevalence'"
CANNED = [
    {"q": "Which counties had the most days with AQI above 100 in 2023?",
     "kw": "unhealthy air quality bad pollution worst",
     "sql": """SELECT c.county_name, e.days_aqi_over_100, e.aqi_days_observed, e.pct_days_aqi_over_100
FROM fact_exposure_county_year e JOIN dim_county c USING (fips)
WHERE e.year = 2023 AND e.days_aqi_over_100 IS NOT NULL
ORDER BY e.days_aqi_over_100 DESC, c.county_name"""},
    {"q": "Top 5 counties by hot days (TMAX >= 90F) in 2022",
     "kw": "hottest heat temperature warmest",
     "sql": """SELECT c.county_name, e.hot_days_90f, e.tmax_days_observed, e.tmax_f_p95
FROM fact_exposure_county_year e JOIN dim_county c USING (fips)
WHERE e.year = 2022 AND e.hot_days_90f IS NOT NULL
ORDER BY e.hot_days_90f DESC, c.county_name LIMIT 5"""},
    {"q": "Average age-adjusted adult asthma prevalence by county in 2023, highest first",
     "kw": "asthma rate percent respiratory",
     "sql": """SELECT c.county_name, ROUND(AVG(o.value_pct), 2) AS asthma_pct_age_adjusted
FROM fact_outcome_county_year o JOIN dim_county c USING (fips)
WHERE o.year = 2023 AND o.measure_id = 'CASTHMA' AND o.value_type = 'Age-adjusted prevalence'
GROUP BY c.county_name ORDER BY asthma_pct_age_adjusted DESC"""},
    {"q": "Is there a relationship between hot days and COPD prevalence?",
     "kw": "correlation correlate heat copd association",
     "sql": f"""SELECT measure_id, COUNT(*) AS n_county_years, ROUND(corr(hot_days_90f, value_pct), 3) AS pearson_r
FROM v_county_year
WHERE {_FILT.format(m='COPD')} AND hot_days_90f IS NOT NULL AND value_pct IS NOT NULL
GROUP BY measure_id"""},
    {"q": "How did median AQI change in Suffolk county from 2018 to 2024?",
     "kw": "suffolk boston trend over time median air quality",
     "sql": """SELECT e.year, e.median_aqi, e.p90_aqi, e.aqi_days_observed
FROM fact_exposure_county_year e JOIN dim_county c USING (fips)
WHERE c.county_name = 'Suffolk' ORDER BY e.year"""},
    {"q": "Which county-years had the worst 30-day rolling AQI peaks?",
     "kw": "rolling average peak worst highest smoke episodes",
     "sql": """WITH r AS (
  SELECT fips, date, AVG(aqi) OVER w AS roll30, COUNT(aqi) OVER w AS n_days
  FROM fact_aqi_daily
  WINDOW w AS (PARTITION BY fips ORDER BY date RANGE BETWEEN INTERVAL 29 DAYS PRECEDING AND CURRENT ROW))
SELECT c.county_name, year(r.date) AS year, ROUND(MAX(r.roll30), 1) AS peak_30day_mean_aqi
FROM r JOIN dim_county c USING (fips)
WHERE r.n_days >= 20
GROUP BY c.county_name, year(r.date) ORDER BY peak_30day_mean_aqi DESC LIMIT 15"""},
    {"q": "Which counties have no AQI monitoring data?",
     "kw": "missing without monitor monitors coverage gaps",
     "sql": """SELECT county_name, fips FROM dim_county
WHERE fips NOT IN (SELECT fips FROM fact_aqi_daily) ORDER BY county_name"""},
    {"q": "Which data tables are county-day vs county-year?",
     "kw": "grain granularity tables views datasets level",
     "sql": """SELECT object_name, object_type, grain, time_unit, period FROM meta_grain
WHERE object_type IN ('table', 'view') ORDER BY grain, object_name"""},
    {"q": "Which counties have the highest COPD prevalence in 2023?",
     "kw": "chronic obstructive pulmonary disease rate percent",
     "sql": f"""SELECT c.county_name, o.value_pct AS copd_pct_age_adjusted, o.ci_low, o.ci_high
FROM fact_outcome_county_year o JOIN dim_county c USING (fips)
WHERE o.year = 2023 AND o.measure_id = 'COPD' AND o.value_type = 'Age-adjusted prevalence'
ORDER BY o.value_pct DESC"""},
    {"q": "How many temperature stations does each county have?",
     "kw": "weather ghcn coverage sensors",
     "sql": "SELECT county_name, n_stations FROM dim_county ORDER BY n_stations DESC, county_name"},
]

STOP = set("the a an of in on for to is are was were how what which who did do does by and or with from at as it me "
           "show tell give list there any".split())


def _tokens(text):
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        w = re.sub(r"ies$", "y", w) if len(w) > 4 else w
        out.add(w[:-1] if w.endswith("s") and len(w) > 3 and not w.endswith("ss") else w)
    return out


def match_canned(text, threshold=0.5):
    """Best canned question for free text, or None. Score = share of query tokens found, blended with fuzzy ratio."""
    q = _tokens(text)
    best, best_score = None, 0.0
    for c in CANNED:
        ct = _tokens(c["q"] + " " + c["kw"])
        hits = len(q & ct)
        overlap = hits / len(q) if q and hits >= 2 else 0.0
        fuzzy = difflib.SequenceMatcher(None, text.lower().strip(), c["q"].lower()).ratio()
        score = max(overlap, fuzzy)
        if score > best_score:
            best, best_score = c, score
    return best if best_score >= threshold else None


# ---------------- entry point ----------------
MIX_WARNING = "Mixes grains: daily exposure should be aggregated to county-year before comparing with annual outcomes"


def _add_notes(con, res):
    if res["sql"]:
        note, mixed = grain_note(con, res["sql"])
        res["notes"] += ([note] if note else []) + ([MIX_WARNING] if mixed else [])


def _llm_answer(con, provider, text, res):
    system = get_schema_context(con)
    msgs, sql = [{"role": "user", "content": text}], None
    res.setdefault("attempts", [])
    res.setdefault("usage", {})
    for attempt in range(2):  # one retry, feeding back the error
        try:
            sql = llm_sql(provider, system, msgs, usage=res["usage"])
            res["attempts"].append(sql)
            if sql.strip().upper().startswith(REFUSAL):
                res["refused"] = True
                res["error"] = "This can't be answered from this data: " + (sql.split(":", 1)[-1].strip() or "out of scope")
                return
            res["sql"] = sql
            res["df"], res["error"] = execute(con, sql), None
            return
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
            if sql is None:
                return
            msgs += [{"role": "assistant", "content": sql},
                     {"role": "user", "content": f"That SQL failed: {e}. Return a corrected single SELECT only."}]


def run_question(con, text, canned_sql=None, provider=None):
    """Answer a question. canned_sql runs a known-good query directly. Returns dict(mode, sql, df, error, notes).

    provider overrides the key-based choice (the eval harness uses this to compare providers).
    """
    provider = provider or get_provider()
    res = {"mode": f"LLM ({provider})" if provider else NO_MODE, "sql": None, "df": None, "error": None, "notes": []}
    if canned_sql:
        res["mode"] = "Canned question (hand-written SQL)"
        res["sql"] = canned_sql
    elif provider:
        _llm_answer(con, provider, text, res)
    else:
        c = match_canned(text)
        if c is None:
            res["error"] = ("This demo answers built-in example questions only. Try one of these: "
                            + "; ".join(x["q"] for x in CANNED))
            return res
        res["sql"] = c["sql"]
        res["notes"].append(f"Matched canned question: {c['q']}")
    if res["sql"] and res["df"] is None and res["error"] is None:
        try:
            res["df"] = execute(con, res["sql"])
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
    _add_notes(con, res)
    return res
