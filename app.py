"""County Climate-Health Explorer (Massachusetts). Streamlit UI; SQL logic lives in nlsql.py."""
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import nlsql

ACCENT, TEXT, MUTED, HAIR = "#c8643c", "#ece6dc", "#8d877d", "rgba(236,230,220,0.10)"
PALETTE = ["#c8643c", "#2fa8a2", "#bf8a2e", "#8c82d8", "#5fae55", "#d0709a"]  # validated on #0e0f11
AGE = "Age-adjusted prevalence"
OUTCOMES = {"Asthma (adults)": "CASTHMA", "COPD (adults)": "COPD"}
CAVEAT = ("Correlation, not causation. Outcome is PLACES model-based adult PREVALENCE (BRFSS-derived small-area "
          "estimates), not ED visits. 14 counties, ecological data, county-years from the same county are not "
          "independent. PLACES releases use different model vintages so year-to-year change is not a clean trend.")

st.set_page_config(page_title="County Climate-Health Explorer", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500&family=Source+Serif+4:wght@400;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, sans-serif; }}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"] {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1180px; padding-top: 3rem; padding-bottom: 5rem; }}
h1, h2, h3, .serif {{ font-family: 'Source Serif 4', Georgia, serif !important; font-weight: 400 !important; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.6rem !important; margin-bottom: .25rem; }}
h2 {{ font-size: 1.6rem !important; margin: 1.5rem 0 .4rem; }}
.sub {{ color: {MUTED}; font-size: 1.02rem; max-width: 46rem; margin-bottom: 1.5rem; }}
.note {{ color: {MUTED}; font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; border-bottom: 1px solid {HAIR}; padding-bottom: .9rem; margin-bottom: 1.2rem; }}
.pill {{ display: inline-block; border: 1px solid {ACCENT}; color: {ACCENT}; border-radius: 999px; padding: .12rem .7rem;
         font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; margin-right: .7rem; }}
.src {{ color: {MUTED}; font-size: .8rem; }}
.caveat {{ border: 1px solid {HAIR}; border-left: 2px solid {ACCENT}; padding: .9rem 1.1rem; color: {TEXT}; font-size: .85rem; margin: 1rem 0 1.4rem; }}
.stat-l {{ color: {MUTED}; font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; }}
.stat-v {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.9rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 2rem; border-bottom: 1px solid {HAIR}; }}
.stTabs [data-baseweb="tab"] {{ background: transparent; font-size: .8rem; letter-spacing: .1em; text-transform: uppercase; padding: .6rem 0; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {ACCENT}; height: 1px; }}
hr {{ border-color: {HAIR}; }}
label p, .stRadio p {{ font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: {MUTED}; }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_con():
    return nlsql.connect()


@st.cache_data
def load_geojson():
    return json.load(open("data/ma_counties.geojson"))


def q(sql, params=None):
    return get_con().cursor().execute(sql, params or []).df()


def head(title, grain, source):
    st.markdown(f"<h2>{title}</h2><span class='pill'>GRAIN: {grain}</span><span class='src'>{source}</span>",
                unsafe_allow_html=True)


def stat(col, label, value):
    col.markdown(f"<div class='stat-l'>{label}</div><div class='stat-v'>{value}</div>", unsafe_allow_html=True)


def style(fig, height=460, **kw):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      font=dict(color=TEXT, family="Inter, sans-serif", size=12), margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=1.08, font=dict(color=MUTED)), hoverlabel=dict(bgcolor="#16171a"), **kw)
    fig.update_xaxes(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=HAIR, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=HAIR, tickfont=dict(color=MUTED))
    return fig


st.markdown("<div class='note'>Correlational, ecological analysis of 14 Massachusetts counties. "
            "Not causal, not individual-level.</div>", unsafe_allow_html=True)
tab_over, tab_time, tab_rel, tab_ask = st.tabs(["Overview", "Exposure over time", "Exposure vs outcome", "Ask the data"])

# ---------------- Overview ----------------
with tab_over:
    st.markdown("<h1>County Climate-Health Explorer</h1>"
                "<div class='sub'>Massachusetts, 2018-2024: air quality and heat exposure next to modeled "
                "respiratory prevalence, county by county.</div>", unsafe_allow_html=True)
    years = q("SELECT DISTINCT year FROM v_county_year ORDER BY year DESC")["year"].tolist()
    c1, c2, c3 = st.columns([1, 1, 2])
    year = c1.selectbox("Year", years, index=years.index(2023) if 2023 in years else 0)
    outcome = c2.selectbox("Outcome", list(OUTCOMES))
    metrics = {f"{outcome} age-adjusted prevalence (%)": "value_pct", "Days AQI above 100": "days_aqi_over_100",
               "Hot days, TMAX 90F or higher": "hot_days_90f"}
    metric = c3.radio("Map metric", list(metrics), horizontal=True)
    df = q("SELECT * FROM v_county_year WHERE year = ? AND measure_id = ? AND value_type = ?",
           [year, OUTCOMES[outcome], AGE])
    col = metrics[metric]

    head(f"{metric}, {year}", "county-year (exposure aggregated from daily)",
         "Sources: CDC PLACES (modeled adult prevalence, not ED visits), EPA AirData, NOAA GHCN-Daily. "
         f"Outcome data year {year}.")
    gj = load_geojson()
    fips_all = [f["properties"]["fips"] for f in gj["features"]]
    base = go.Choroplethmap(geojson=gj, featureidkey="properties.fips", locations=fips_all, z=[0] * len(fips_all),
                            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
                            marker=dict(line=dict(color="#6b665e", width=0.8)), hoverinfo="skip")
    shown = go.Choroplethmap(geojson=gj, featureidkey="properties.fips", locations=df["fips"], z=df[col],
                             text=df["county_name"], hovertemplate="%{text}: %{z}<extra></extra>",
                             colorscale=[[0, "#3a2a24"], [1, "#e8895a"]], marker=dict(line=dict(color="#6b665e", width=0.8), opacity=0.9),
                             colorbar=dict(thickness=8, len=0.6, tickfont=dict(color=MUTED), outlinewidth=0))
    fig = go.Figure([base, shown])
    fig.update_layout(map=dict(style="carto-darkmatter", center=dict(lat=42.15, lon=-71.8), zoom=6.6))
    st.plotly_chart(style(fig, 480), width="stretch")
    if df[col].isna().any():
        names = ", ".join(df.loc[df[col].isna(), "county_name"])
        st.caption(f"No data for this metric (outline only, never imputed): {names}.")

    tbl = df[["county_name", "value_pct", "ci_low", "ci_high", "days_aqi_over_100", "pct_days_aqi_over_100",
              "aqi_days_observed", "hot_days_90f", "tmax_days_observed"]]
    tbl.columns = ["County", "Prevalence %", "CI low", "CI high", "Days AQI>100", "% days AQI>100",
                   "AQI days observed", "Hot days >=90F", "TMAX days observed"]
    fmt = {c: "{:.0f}" for c in ["Days AQI>100", "AQI days observed", "Hot days >=90F", "TMAX days observed"]}
    fmt.update({"Prevalence %": "{:.1f}", "CI low": "{:.1f}", "CI high": "{:.1f}", "% days AQI>100": "{:.2f}"})
    st.dataframe(tbl.style.format(fmt, na_rep="n/a"), hide_index=True, width="stretch")
    st.caption("n/a means no monitor or station data. Click a column header to sort.")

# ---------------- Exposure over time ----------------
with tab_time:
    metric_t = st.radio("Daily metric", ["Daily AQI", "Daily TMAX (F)"], horizontal=True)
    table, ycol, ylabel, src = (("fact_aqi_daily", "aqi", "AQI", "EPA AirData daily AQI by county, 2018-2024")
                                if metric_t == "Daily AQI" else
                                ("fact_temp_daily", "tmax_f", "TMAX (F)", "NOAA GHCN-Daily TMAX, mean of reporting stations, 2018-2024"))
    names = q("SELECT county_name FROM dim_county ORDER BY 1")["county_name"].tolist()
    picks = st.multiselect("Counties (up to 6)", names, default=["Suffolk", "Worcester", "Berkshire"], max_selections=6)
    head(metric_t, "county-day", src)
    st.caption("Exposure only. Daily exposure is never compared with outcomes on a daily basis: outcomes exist only per county-year.")
    if picks:
        d = q(f"SELECT c.county_name, f.date, f.{ycol} AS v FROM {table} f JOIN dim_county c USING (fips) "
              f"WHERE c.county_name IN (SELECT unnest(?)) ORDER BY 1, 2", [picks])
        fig = go.Figure()
        for i, name in enumerate(picks):
            s = d[d.county_name == name].set_index("date")["v"]
            s.index = pd.to_datetime(s.index)
            if s.empty:
                st.caption(f"{name}: no data in this table.")
                continue
            roll = s.rolling("30D", min_periods=15).mean()
            fig.add_trace(go.Scatter(x=s.index, y=s, mode="markers", marker=dict(size=3, color=PALETTE[i], opacity=0.22),
                                     name=f"{name} daily", legendgroup=name, showlegend=False,
                                     hovertemplate=f"{name}: %{{y:.0f}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=roll.index, y=roll, mode="lines", line=dict(color=PALETTE[i], width=2),
                                     name=f"{name} (30-day mean)", legendgroup=name,
                                     hovertemplate=f"{name} 30-day mean: %{{y:.1f}}<extra></extra>"))
        fig.update_yaxes(title=ylabel)
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06))
        st.plotly_chart(style(fig, 520, hovermode="x unified"), width="stretch")
        st.caption("Faint points are daily values; lines are 30-day rolling means (at least 15 observed days in the window).")

# ---------------- Exposure vs outcome ----------------
with tab_rel:
    st.markdown(f"<div class='caveat'>{CAVEAT}</div>", unsafe_allow_html=True)
    xs = {"Days AQI above 100": "days_aqi_over_100", "% of days AQI above 100": "pct_days_aqi_over_100",
          "Median AQI": "median_aqi", "Hot days, TMAX 90F or higher": "hot_days_90f", "95th percentile TMAX (F)": "tmax_f_p95"}
    c1, c2, c3 = st.columns(3)
    xl = c1.selectbox("Exposure (x)", list(xs))
    yl = c2.selectbox("Outcome (y)", list(OUTCOMES), key="rel_y")
    hi = c3.selectbox("Highlight county", ["None"] + q("SELECT county_name FROM dim_county ORDER BY 1")["county_name"].tolist())
    xc = xs[xl]
    d = q("SELECT county_name, year, * EXCLUDE (county_name, year) FROM v_county_year WHERE measure_id = ? AND value_type = ?",
          [OUTCOMES[yl], AGE])
    n_all = len(d)
    d = d.dropna(subset=[xc, "value_pct"])
    head(f"{xl} vs {yl} age-adjusted prevalence", "county-year on both axes (exposure aggregated from county-day)",
         "Sources: EPA AirData / NOAA GHCN-Daily (exposure), CDC PLACES (modeled prevalence). 2018-2023.")
    st.caption(f"{n_all - len(d)} of {n_all} county-years dropped because exposure or outcome is missing "
               f"(for example, Nantucket has no AQI monitor). {len(d)} plotted.")
    if len(d) >= 3:
        x, y = d[xc].to_numpy(float), d["value_pct"].to_numpy(float)
        slope, icept = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        rho = np.corrcoef(d[xc].rank(), d["value_pct"].rank())[0, 1]
        fig = go.Figure()
        other = d[d.county_name != hi]
        fig.add_trace(go.Scatter(x=other[xc], y=other["value_pct"], mode="markers", name="County-year",
                                 marker=dict(size=8, color=TEXT, opacity=0.55, line=dict(color="#0e0f11", width=1)),
                                 customdata=other[["county_name", "year"]],
                                 hovertemplate="%{customdata[0]} %{customdata[1]}<br>x: %{x}<br>y: %{y}%<extra></extra>"))
        if hi != "None":
            h = d[d.county_name == hi]
            fig.add_trace(go.Scatter(x=h[xc], y=h["value_pct"], mode="markers", name=hi,
                                     marker=dict(size=10, color=ACCENT, line=dict(color="#0e0f11", width=1)),
                                     customdata=h[["county_name", "year"]],
                                     hovertemplate="%{customdata[0]} %{customdata[1]}<br>x: %{x}<br>y: %{y}%<extra></extra>"))
        xx = np.array([x.min(), x.max()])
        fig.add_trace(go.Scatter(x=xx, y=slope * xx + icept, mode="lines", name="OLS fit",
                                 line=dict(color=ACCENT, width=2, dash="dot"), hoverinfo="skip"))
        fig.update_xaxes(title=xl)
        fig.update_yaxes(title=f"{yl} age-adjusted prevalence (%)")
        st.plotly_chart(style(fig, 480), width="stretch")
        s1, s2, s3, s4 = st.columns(4)
        stat(s1, "Pearson r", f"{r:.2f}")
        stat(s2, "Spearman rho", f"{rho:.2f}")
        stat(s3, "n county-years", len(d))
        stat(s4, "OLS slope", f"{slope:.3f}")
        st.caption("Points from the same county are not independent, so n overstates the effective sample size; "
                   "treat r as descriptive, not as a test.")
    else:
        st.warning("Not enough complete county-years to plot.")

# ---------------- Ask the data ----------------
with tab_ask:
    head("Ask the data", "depends on the tables used (shown below each answer)",
         "Questions are answered with read-only SQL over the tables described in meta_grain.")
    con = get_con()
    provider = nlsql.get_provider()
    st.caption(f"Mode: LLM ({provider})" if provider else f"Mode: {nlsql.NO_MODE}")
    text, run = "", False
    if provider:
        text = st.text_area("Question", placeholder="e.g. Which counties had the most days with AQI above 100 in 2023?")
        run = st.button("Run", type="primary")
    st.markdown("<div class='stat-l' style='margin-top:1rem'>Example questions</div>", unsafe_allow_html=True)
    cols = st.columns(2)
    for i, c in enumerate(nlsql.CANNED):
        if cols[i % 2].button(c["q"], key=f"canned{i}", width="stretch"):
            st.session_state["res"] = nlsql.run_question(con, c["q"], canned_sql=c["sql"])
    if run and text.strip():
        with st.spinner("Running"):
            st.session_state["res"] = nlsql.run_question(con, text.strip())
    res = st.session_state.get("res")
    if res:
        st.markdown("---")
        st.caption(f"Ran in mode: {res['mode']}")
        if res["error"]:
            st.error(res["error"])
        for n in res["notes"]:
            (st.warning if n.startswith("Mixes grains") else st.caption)(n)
        if res["sql"]:
            st.code(res["sql"], language="sql")
        if res["df"] is not None:
            st.dataframe(res["df"].style.format(na_rep="n/a"), hide_index=True, width="stretch")
            st.download_button("Download CSV", res["df"].to_csv(index=False), "result.csv", "text/csv")
            st.caption(f"{len(res['df'])} rows (capped at {nlsql.ROW_LIMIT}).")
