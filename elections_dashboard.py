"""
elections_dashboard.py
======================
5-Page Streamlit Dashboard — Democratic Participation Intelligence
IIM Shillong · India Assembly Elections 2009-2021

SETUP:
    pip install streamlit plotly pandas numpy scipy scikit-learn

RUN (from the folder containing data.csv and analysis.py):
    streamlit run elections_dashboard.py
"""

import sys
import os

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings

warnings.filterwarnings("ignore")

# Make sure analysis.py is importable from the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import load_and_process

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be the very first Streamlit call)
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="DataDash Elections",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"]            { font-family: 'DM Sans', sans-serif; }
h1, h2, h3                            { font-family: 'Syne', sans-serif !important; }

[data-testid="stSidebar"]             { background: linear-gradient(180deg,#0a0e1a,#111827); border-right:1px solid #1e293b; }
[data-testid="stSidebar"] *           { color:#e2e8f0 !important; }
[data-testid="stSidebar"] label       { color:#94a3b8 !important; font-size:0.78rem; text-transform:uppercase; letter-spacing:.08em; }

.main,[data-testid="stAppViewContainer"]{ background:#0d1117; }
[data-testid="block-container"]         { padding-top:1.5rem; padding-bottom:2rem; }

.page-banner{
    background:linear-gradient(135deg,#1a1f35 0%,#0f172a 50%,#1a1f35 100%);
    border:1px solid #1e3a5f; border-left:4px solid #3b82f6;
    border-radius:12px; padding:22px 30px; margin-bottom:20px;
}
.page-banner h1{ font-family:'Syne',sans-serif; font-size:1.9rem; font-weight:800; color:#f1f5f9; margin:0 0 4px 0; }
.page-banner p { color:#64748b; font-size:.88rem; margin:0; }

.kpi-card{
    background:linear-gradient(135deg,#1e293b,#0f172a);
    border:1px solid #1e3a5f; border-radius:12px; padding:18px 22px;
    position:relative; overflow:hidden;
}
.kpi-card::before{
    content:''; position:absolute; top:0; left:0; right:0; height:3px;
    background:linear-gradient(90deg,#3b82f6,#8b5cf6); border-radius:12px 12px 0 0;
}
.kpi-value { font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; color:#f1f5f9; line-height:1; margin-bottom:4px; }
.kpi-label { font-size:.75rem; color:#64748b; text-transform:uppercase; letter-spacing:.08em; font-weight:500; }
.kpi-delta { font-size:.8rem; color:#10b981; margin-top:6px; font-weight:500; }
.kpi-delta.neg { color:#ef4444; }

.sec-head{
    font-family:'Syne',sans-serif; font-size:1.05rem; font-weight:700;
    color:#e2e8f0; margin:22px 0 10px; padding-bottom:7px;
    border-bottom:1px solid #1e293b;
}
.insight-box{
    background:#141c2e; border:1px solid #1e3a5f; border-left:3px solid #8b5cf6;
    border-radius:8px; padding:13px 17px; margin:8px 0;
    font-size:.87rem; color:#94a3b8; line-height:1.6;
}
.insight-box strong { color:#c4b5fd; }
.alert-red  { background:rgba(239,68,68,.1);  border:1px solid rgba(239,68,68,.3);  border-radius:8px; padding:12px 16px; color:#fca5a5; font-size:.84rem; margin-bottom:8px; }
.alert-amber{ background:rgba(245,158,11,.1); border:1px solid rgba(245,158,11,.3); border-radius:8px; padding:12px 16px; color:#fcd34d; font-size:.84rem; margin-bottom:8px; }
.alert-green{ background:rgba(16,185,129,.1); border:1px solid rgba(16,185,129,.3); border-radius:8px; padding:12px 16px; color:#6ee7b7; font-size:.84rem; margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# CHART / COLOUR HELPERS
# ══════════════════════════════════════════════════════════════════
QUAL = [
    "#3b82f6","#8b5cf6","#14b8a6","#f59e0b","#ef4444",
    "#10b981","#ec4899","#6366f1","#0ea5e9","#a855f7",
]

# BASE_LAYOUT intentionally does NOT include 'legend'.
# Pass legend config explicitly per chart via the cl() helper.
BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#94a3b8"),
    margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(bgcolor="#1e293b", bordercolor="#334155", font_color="#e2e8f0"),
)


def cl(height=320, legend_cfg=None, **extra):
    """Build a Plotly layout dict safely — no duplicate keys."""
    layout = dict(**BASE_LAYOUT, height=height)
    layout.update(extra)                    # extra kwargs (xaxis, yaxis, title, …)
    if legend_cfg is not None:
        layout["legend"] = legend_cfg      # add legend only when explicitly requested
    return layout


def kpi_card(col, value, label, delta=None, neg=False):
    css_cls = "neg" if neg else ""
    arrow   = "▼" if neg else "▲"
    delta_html = (
        f'<div class="kpi-delta {css_cls}">{arrow} {delta}</div>'
        if delta is not None else ""
    )
    col.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'{delta_html}</div>',
        unsafe_allow_html=True,
    )


def sec(title):
    st.markdown(f'<div class="sec-head">{title}</div>', unsafe_allow_html=True)


def insight(html):
    st.markdown(f'<div class="insight-box">{html}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# DATA LOAD  (cached across reruns)
# ══════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="Crunching 122 K records …")
def get_data():
    return load_and_process("data.csv")


data       = get_data()
raw        = data["raw"]
const_df   = data["const_df"]
const_full = data["const_full"]
pf         = data["pf"]
state_df   = data["state_df"]

# ══════════════════════════════════════════════════════════════════
# SIDEBAR — navigation + global filters
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:18px 0 26px">
      <div style="font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;
                  background:linear-gradient(90deg,#3b82f6,#8b5cf6);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        🗳️ DataDash
      </div>
      <div style="font-size:.68rem;color:#475569;letter-spacing:.14em;
                  text-transform:uppercase;margin-top:2px;">
        Elections Intelligence
      </div>
    </div>""", unsafe_allow_html=True)

    # Non-empty label + label_visibility="collapsed" fixes the accessibility warning
    page = st.radio(
        label="Page navigation",
        options=[
            "🏛️  National Overview",
            "📈  Participation Trends",
            "⚙️  Efficiency & Structure",
            "🎯  Prioritisation",
            "🔮  Forward-Looking Analytics",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:.73rem;color:#475569;text-transform:uppercase;"
        "letter-spacing:.08em;margin-bottom:8px;'>Global Filters</div>",
        unsafe_allow_html=True,
    )

    all_states = sorted(raw["state_name"].unique())
    sel_states = st.multiselect("States", all_states, default=[], placeholder="All states")

    all_years  = sorted(raw["year"].unique())
    sel_years  = st.multiselect("Election Years", all_years, default=[], placeholder="All years")

    all_types  = sorted(raw["ac_type"].dropna().unique())
    sel_types  = st.multiselect("Constituency Type", all_types, default=[], placeholder="All types")

    st.markdown("---")
    st.markdown(
        "<div style='font-size:.7rem;color:#334155;line-height:1.7;'>"
        "<b style='color:#475569;'>Dataset</b><br>"
        "India Assembly Elections<br>"
        "2009 – 2021 · 32 States<br>"
        "122,559 candidate records</div>",
        unsafe_allow_html=True,
    )


# ─── Filter helper ────────────────────────────────────────────────
def apply_filter(frame, year_col="year"):
    f = frame.copy()
    if sel_states and "state_name" in f.columns:
        f = f[f["state_name"].isin(sel_states)]
    if sel_years and year_col in f.columns:
        f = f[f[year_col].isin(sel_years)]
    if sel_types and "ac_type" in f.columns:
        f = f[f["ac_type"].isin(sel_types)]
    return f


# ══════════════════════════════════════════════════════════════════
# PAGE 1 — NATIONAL OVERVIEW
# ══════════════════════════════════════════════════════════════════
if page.startswith("🏛️"):
    st.markdown("""
    <div class="page-banner">
      <h1>🏛️ National Overview &amp; Landscape</h1>
      <p>Macro view of democratic participation across India's assembly elections (2009–2021)</p>
    </div>""", unsafe_allow_html=True)

    fd = apply_filter(const_df)

    # KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_card(k1, f"{fd['turnout_percentage'].mean():.1f}%", "National Avg Turnout")
    kpi_card(k2, f"{fd['ac_name'].nunique():,}",             "Unique Constituencies")
    kpi_card(k3, f"{fd['state_name'].nunique()}",            "States Covered")
    kpi_card(k4, f"{fd['year'].nunique()}",                  "Election Cycles")
    kpi_card(k5, f"{fd['total_votes'].sum() / 1e6:.0f}M",   "Total Votes Cast")

    st.markdown("---")
    col_l, col_r = st.columns([3, 2])

    # Choropleth
    with col_l:
        sec("🗺️ State-wise Average Voter Turnout")
        state_avg = (
            fd.groupby("state_name")["turnout_percentage"]
            .mean()
            .reset_index()
            .rename(columns={"turnout_percentage": "avg_turnout"})
        )
        state_avg["avg_turnout"] = state_avg["avg_turnout"].round(2)

        india_geojson = (
            "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112"
            "/raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson"
        )
        fig_map = px.choropleth(
            state_avg,
            geojson=india_geojson,
            featureidkey="properties.ST_NM",
            locations="state_name",
            color="avg_turnout",
            color_continuous_scale="RdYlGn",
            range_color=[50, 95],
            labels={"avg_turnout": "Avg Turnout %"},
        )
        fig_map.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
        fig_map.update_layout(
            **cl(420,
                 coloraxis_colorbar=dict(
                     title="Turnout %",
                     tickfont=dict(color="#94a3b8"),
                     titlefont=dict(color="#94a3b8"),
                     bgcolor="rgba(0,0,0,0)",
                     borderwidth=0,
                 )),
            geo=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_map, use_container_width=True)

    # State bar ranking
    with col_r:
        sec("📊 State Rankings by Avg Turnout")
        ranked = state_avg.sort_values("avg_turnout", ascending=True)
        fig_bar = go.Figure(go.Bar(
            x=ranked["avg_turnout"],
            y=ranked["state_name"],
            orientation="h",
            marker=dict(
                color=ranked["avg_turnout"],
                colorscale="RdYlGn", cmin=50, cmax=95,
                showscale=False,
            ),
            text=ranked["avg_turnout"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            textfont=dict(color="#94a3b8", size=9),
        ))
        fig_bar.add_vline(
            x=fd["turnout_percentage"].mean(),
            line_dash="dot", line_color="#3b82f6",
            annotation_text="National Avg",
            annotation_font_color="#3b82f6",
        )
        fig_bar.update_layout(**cl(
            420,
            xaxis=dict(range=[0, 106], showgrid=True, gridcolor="#1e293b"),
            yaxis=dict(tickfont=dict(size=9)),
        ))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    cl1, cl2 = st.columns(2)

    # Year trend with confidence band
    with cl1:
        sec("📅 National Turnout by Election Year")
        yr = fd.groupby("year")["turnout_percentage"].agg(["mean", "std"]).reset_index()
        yr.columns = ["year", "mean", "std"]
        yr["std"] = yr["std"].fillna(0)
        fig_yr = go.Figure()
        fig_yr.add_trace(go.Scatter(
            x=yr["year"], y=yr["mean"] + yr["std"],
            fill=None, mode="lines",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
        ))
        fig_yr.add_trace(go.Scatter(
            x=yr["year"], y=yr["mean"] - yr["std"],
            fill="tonexty", mode="lines",
            line=dict(color="rgba(0,0,0,0)"),
            fillcolor="rgba(59,130,246,0.15)",
            name="±1 Std Dev",
        ))
        fig_yr.add_trace(go.Scatter(
            x=yr["year"], y=yr["mean"],
            mode="lines+markers",
            line=dict(color="#3b82f6", width=2.5),
            marker=dict(size=7, color="#3b82f6"),
            name="Avg Turnout",
        ))
        fig_yr.update_layout(**cl(
            300,
            legend_cfg=dict(orientation="h", y=1.02),
            xaxis=dict(tickmode="linear", gridcolor="#1e293b"),
            yaxis=dict(title="Turnout %", gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_yr, use_container_width=True)

    # AC-type trend
    with cl2:
        sec("🏷️ Turnout by Constituency Type over Time")
        type_yr = fd.groupby(["ac_type", "year"])["turnout_percentage"].mean().reset_index()
        type_labels = {
            "GEN": "General", "SC": "Sched. Caste",
            "ST": "Sched. Tribe", "BL": "Border/LoC",
        }
        type_yr["Type"] = type_yr["ac_type"].map(type_labels).fillna(type_yr["ac_type"])
        fig_type = px.line(
            type_yr, x="year", y="turnout_percentage",
            color="Type", markers=True,
            color_discrete_sequence=QUAL,
            labels={"turnout_percentage": "Avg Turnout %", "year": ""},
        )
        fig_type.update_layout(**cl(
            300,
            legend_cfg=dict(title="", orientation="h", y=1.02),
            xaxis=dict(gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_type, use_container_width=True)

    top3 = state_avg.nlargest(3, "avg_turnout")["state_name"].tolist()
    bot3 = state_avg.nsmallest(3, "avg_turnout")["state_name"].tolist()
    insight(
        f"📌 <strong>Key Finding:</strong> National average turnout is "
        f"<strong>{fd['turnout_percentage'].mean():.1f}%</strong> across "
        f"<strong>{fd['ac_name'].nunique():,}</strong> unique constituencies. "
        f"Highest-participation states: <strong>{', '.join(top3)}</strong>. "
        f"Chronically low: <strong>{', '.join(bot3)}</strong> — indicating systemic barriers "
        "in large Hindi-belt states (scale, logistics, perceived vote impact)."
    )


# ══════════════════════════════════════════════════════════════════
# PAGE 2 — PARTICIPATION TRENDS & DRIVERS
# ══════════════════════════════════════════════════════════════════
elif page.startswith("📈"):
    st.markdown("""
    <div class="page-banner">
      <h1>📈 Participation Trends &amp; Drivers</h1>
      <p>Persistently low, declining, and volatile constituencies — and the root causes behind participation gaps</p>
    </div>""", unsafe_allow_html=True)

    fpf = apply_filter(pf, year_col="latest_year")
    fcd = apply_filter(const_df)

    tab1, tab2, tab3 = st.tabs(["📉 Low & Declining", "🌊 Volatile", "🔍 Driver Analysis"])

    # ── Tab 1 ──────────────────────────────────────────────────
    with tab1:
        c1, c2 = st.columns(2)

        with c1:
            sec("Persistently Low Turnout — Bottom 15%")
            p15 = fpf["avg_turnout"].quantile(0.15)
            low_const = fpf[fpf["avg_turnout"] <= p15].sort_values("avg_turnout").head(25)
            fig_low = px.bar(
                low_const, x="avg_turnout", y="ac_name", orientation="h",
                color="avg_turnout",
                color_continuous_scale="RdYlGn",
                range_color=[40, 70],
                hover_data=["state_name", "n_elections"],
                labels={"avg_turnout": "Avg Turnout %", "ac_name": "Constituency"},
            )
            fig_low.update_layout(**cl(
                460,
                coloraxis_showscale=False,
                yaxis=dict(tickfont=dict(size=9)),
                xaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_low, use_container_width=True)

        with c2:
            sec("Steepest Declining Trends (≥ 3 Cycles)")
            declining = (
                fpf[fpf["n_elections"] >= 3]
                .nsmallest(25, "trend_slope")[
                    ["ac_name", "state_name", "avg_turnout", "trend_slope", "n_elections"]
                ]
            )
            fig_dec = px.scatter(
                declining, x="trend_slope", y="avg_turnout",
                size="n_elections", color="state_name",
                hover_data=["ac_name"],
                labels={"trend_slope": "Slope (%/yr)", "avg_turnout": "Avg Turnout %"},
                color_discrete_sequence=QUAL,
            )
            fig_dec.add_vline(
                x=0, line_dash="dot", line_color="#ef4444",
                annotation_text="Zero slope", annotation_font_color="#ef4444",
            )
            fig_dec.update_layout(**cl(
                460,
                showlegend=False,
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_dec, use_container_width=True)

        # State-wise % low-turnout
        sec("State-wise Share of Low-Turnout Constituencies")
        thresh = fpf["avg_turnout"].quantile(0.25)

        state_pct_rows = []
        for sname, grp in fpf.groupby("state_name"):
            pct = (grp["avg_turnout"] < thresh).sum() / max(len(grp), 1) * 100
            state_pct_rows.append({"state_name": sname, "pct_low": pct})
        state_pct = pd.DataFrame(state_pct_rows).sort_values("pct_low", ascending=False)

        fig_sl = px.bar(
            state_pct.head(20), x="state_name", y="pct_low",
            color="pct_low", color_continuous_scale="Reds",
            labels={"pct_low": "% Low-Turnout Constituencies", "state_name": ""},
        )
        fig_sl.update_layout(**cl(
            270,
            coloraxis_showscale=False,
            xaxis=dict(tickangle=-35, gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_sl, use_container_width=True)

    # ── Tab 2 ──────────────────────────────────────────────────
    with tab2:
        sec("Most Volatile Constituencies (Coefficient of Variation)")
        c1, c2 = st.columns([2, 1])

        with c1:
            volatile = (
                fpf[fpf["n_elections"] >= 3]
                .nlargest(30, "cv")[
                    ["ac_name", "state_name", "avg_turnout", "cv", "n_elections", "trend_slope"]
                ]
            )
            fig_vol = px.scatter(
                volatile, x="avg_turnout", y="cv",
                size="n_elections", color="state_name", text="ac_name",
                labels={"cv": "CV (%)", "avg_turnout": "Avg Turnout %"},
                color_discrete_sequence=QUAL,
            )
            fig_vol.update_traces(textposition="top center", textfont_size=8)
            fig_vol.update_layout(**cl(
                400, showlegend=False,
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_vol, use_container_width=True)

        with c2:
            sec("Volatility by State (Median CV)")
            sv_rows = []
            for sname, grp in fpf.groupby("state_name"):
                sv_rows.append({"state_name": sname, "median_cv": grp["cv"].median()})
            sv = (
                pd.DataFrame(sv_rows)
                .sort_values("median_cv", ascending=False)
                .head(15)
            )
            fig_sv = px.bar(
                sv, x="median_cv", y="state_name", orientation="h",
                color="median_cv", color_continuous_scale="Oranges",
                labels={"median_cv": "Median CV (%)", "state_name": ""},
            )
            fig_sv.update_layout(**cl(
                400,
                coloraxis_showscale=False,
                yaxis=dict(tickfont=dict(size=10)),
                xaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_sv, use_container_width=True)

        sec("Turnout Volatility Distribution across Constituencies")
        q90 = fpf["cv"].quantile(0.90)
        fig_hist = go.Figure(go.Histogram(
            x=fpf["cv"], nbinsx=40,
            marker=dict(color="#8b5cf6", opacity=0.8),
            name="CV",
        ))
        fig_hist.add_vline(
            x=q90, line_dash="dash", line_color="#f59e0b",
            annotation_text=f"90th pct = {q90:.1f}%",
            annotation_font_color="#f59e0b",
        )
        fig_hist.update_layout(**cl(
            240,
            xaxis=dict(title="CV (%)", gridcolor="#1e293b"),
            yaxis=dict(title="Count", gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Tab 3 ──────────────────────────────────────────────────
    with tab3:
        sec("Driver Relationships with Turnout")
        sample_n = min(3000, len(fcd))

        c1, c2 = st.columns(2)
        with c1:
            s1 = fcd.dropna(subset=["total_electors"]).sample(sample_n, random_state=42)
            fig_e = px.scatter(
                s1, x="total_electors", y="turnout_percentage",
                opacity=0.4, trendline="lowess",
                color_discrete_sequence=["#3b82f6"],
                labels={"total_electors": "Total Electors", "turnout_percentage": "Turnout %"},
                title="Turnout vs Electorate Size",
            )
            fig_e.update_layout(**cl(
                320, showlegend=False,
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_e, use_container_width=True)

        with c2:
            s2 = fcd.dropna(subset=["ac_total_candidates"]).sample(sample_n, random_state=42)
            fig_c = px.scatter(
                s2, x="ac_total_candidates", y="turnout_percentage",
                color="ac_type", opacity=0.4, trendline="lowess",
                labels={"ac_total_candidates": "No. of Candidates", "turnout_percentage": "Turnout %"},
                color_discrete_sequence=QUAL,
                title="Turnout vs Number of Candidates",
            )
            fig_c.update_layout(**cl(
                320,
                legend_cfg=dict(title="Type", orientation="h", y=-0.22),
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_c, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            s3 = fcd.dropna(subset=["margin_percentage"]).sample(sample_n, random_state=42)
            fig_m = px.scatter(
                s3, x="margin_percentage", y="turnout_percentage",
                opacity=0.4, trendline="lowess",
                color_discrete_sequence=["#14b8a6"],
                labels={"margin_percentage": "Margin of Victory (%)", "turnout_percentage": "Turnout %"},
                title="Turnout vs Competitiveness (Margin)",
            )
            fig_m.update_layout(**cl(
                320, showlegend=False,
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_m, use_container_width=True)

        with c4:
            num_cols = ["turnout_percentage", "total_electors", "ac_total_candidates", "margin_percentage"]
            corr_m = fcd[num_cols].corr().round(3)
            fig_corr = px.imshow(
                corr_m,
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, text_auto=True,
                title="Correlation Matrix",
                labels=dict(color="Pearson r"),
            )
            fig_corr.update_layout(**cl(320))
            st.plotly_chart(fig_corr, use_container_width=True)

        sec("Turnout Distribution — Electorate Size vs Candidate Load")
        c5, c6 = st.columns(2)

        with c5:
            bx1 = fcd.dropna(subset=["electorate_size_cat"])
            fig_b1 = px.box(
                bx1, x="electorate_size_cat", y="turnout_percentage",
                color="electorate_size_cat", color_discrete_sequence=QUAL,
                labels={"electorate_size_cat": "Electorate Size", "turnout_percentage": "Turnout %"},
                points=False,
            )
            fig_b1.update_layout(**cl(
                290, showlegend=False,
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_b1, use_container_width=True)

        with c6:
            bx2 = fcd.dropna(subset=["candidate_cat"])
            fig_b2 = px.box(
                bx2, x="candidate_cat", y="turnout_percentage",
                color="candidate_cat", color_discrete_sequence=QUAL,
                labels={"candidate_cat": "Candidates", "turnout_percentage": "Turnout %"},
                points=False,
            )
            fig_b2.update_layout(**cl(
                290, showlegend=False,
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_b2, use_container_width=True)

        insight(
            "📌 <strong>Driver Findings:</strong> Electorate size is <strong>negatively correlated</strong> "
            "with turnout — very large constituencies (&gt;277K electors) average ~62% vs ~78% for small ones. "
            "Candidate count shows an even stronger negative relationship: 25+ candidates correlates with "
            "~15 pp lower turnout. <strong>Competitive races (margin &lt;5%)</strong> show slightly higher "
            "engagement, confirming that perceived vote impact is a key motivator."
        )


# ══════════════════════════════════════════════════════════════════
# PAGE 3 — EFFICIENCY & STRUCTURE
# ══════════════════════════════════════════════════════════════════
elif page.startswith("⚙️"):
    st.markdown("""
    <div class="page-banner">
      <h1>⚙️ Efficiency &amp; Structural Insights</h1>
      <p>Which large constituencies beat the odds, and what structural factors determine participation?</p>
    </div>""", unsafe_allow_html=True)

    fpf = apply_filter(pf, year_col="latest_year")
    fcd = apply_filter(const_df)

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    q75e = fcd["total_electors"].quantile(0.75)
    q25e = fcd["total_electors"].quantile(0.25)
    lgt  = fcd[fcd["total_electors"] >  q75e]["turnout_percentage"].mean()
    smt  = fcd[fcd["total_electors"] <= q25e]["turnout_percentage"].mean()
    hct  = fcd[fcd["ac_total_candidates"] > 25]["turnout_percentage"].mean()
    lct  = fcd[fcd["ac_total_candidates"] <= 8]["turnout_percentage"].mean()
    kpi_card(k1, f"{lgt:.1f}%", "Large-Electorate Avg Turnout")
    kpi_card(k2, f"{smt:.1f}%", "Small-Electorate Avg Turnout")
    kpi_card(k3, f"{hct:.1f}%", "25+ Candidates Avg Turnout")
    kpi_card(k4, f"{lct:.1f}%", "≤8 Candidates Avg Turnout")

    st.markdown("---")

    # Efficiency Quadrant
    sec("🏆 Efficiency Champions — Large Electorate Yet High Turnout")
    pfe = fpf.dropna(subset=["total_electors", "avg_turnout"]).copy()
    large_q     = pfe["total_electors"].quantile(0.75)
    med_turnout = pfe["avg_turnout"].median()

    def assign_quadrant(row):
        big  = row["total_electors"] >= large_q
        high = row["avg_turnout"]    >= med_turnout
        if big  and high:      return "Efficiency Champions"
        if big  and not high:  return "Underperformers"
        if not big and high:   return "High Turnout / Small"
        return "Low Turnout / Small"

    pfe["quadrant"] = pfe.apply(assign_quadrant, axis=1)

    qcolors = {
        "Efficiency Champions": "#10b981",
        "High Turnout / Small": "#3b82f6",
        "Underperformers":      "#ef4444",
        "Low Turnout / Small":  "#64748b",
    }
    sample_pfe = pfe.sample(min(2000, len(pfe)), random_state=42)
    fig_q = px.scatter(
        sample_pfe,
        x="total_electors", y="avg_turnout",
        color="quadrant", color_discrete_map=qcolors,
        opacity=0.7,
        hover_data=["ac_name", "state_name", "n_elections"],
        labels={"total_electors": "Total Electors", "avg_turnout": "Avg Turnout %"},
    )
    fig_q.add_vline(
        x=large_q, line_dash="dot", line_color="#475569",
        annotation_text=f"75th pct = {large_q / 1000:.0f}K",
        annotation_font_color="#94a3b8",
    )
    fig_q.add_hline(
        y=med_turnout, line_dash="dot", line_color="#475569",
        annotation_text=f"Median = {med_turnout:.1f}%",
        annotation_font_color="#94a3b8",
    )
    fig_q.update_layout(**cl(
        400,
        legend_cfg=dict(title="", orientation="h", y=1.02),
        xaxis=dict(gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
    ))
    st.plotly_chart(fig_q, use_container_width=True)

    champions = pfe[pfe["quadrant"] == "Efficiency Champions"].nlargest(10, "avg_turnout")[
        ["ac_name", "state_name", "avg_turnout", "total_electors", "n_elections", "trend_slope"]
    ]
    st.dataframe(
        champions.style
                 .background_gradient(subset=["avg_turnout"], cmap="Greens")
                 .format({
                     "avg_turnout": "{:.1f}%",
                     "total_electors": "{:,.0f}",
                     "trend_slope": "{:+.3f}",
                 }),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")
    sec("🎯 Candidate Load vs Participation")
    c1, c2 = st.columns(2)

    with c1:
        cg = fcd.groupby("candidate_cat", observed=True).agg(
            avg_t=("turnout_percentage", "mean"),
            std_t=("turnout_percentage", "std"),
        ).reset_index()
        cg["std_t"] = cg["std_t"].fillna(0)
        fig_cg = go.Figure(go.Bar(
            x=cg["candidate_cat"].astype(str),
            y=cg["avg_t"],
            error_y=dict(
                type="data", array=cg["std_t"].tolist(),
                visible=True, color="#334155", thickness=1.5,
            ),
            marker_color=["#10b981", "#3b82f6", "#f59e0b", "#ef4444"],
            text=cg["avg_t"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
        ))
        fig_cg.update_layout(**cl(
            310,
            title="Avg Turnout by Candidate Load",
            xaxis=dict(title="Candidate Group"),
            yaxis=dict(title="Avg Turnout %", range=[0, 100], gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_cg, use_container_width=True)

    with c2:
        vio = fcd.dropna(subset=["competitiveness"])
        fig_vio = px.violin(
            vio, x="competitiveness", y="turnout_percentage",
            color="competitiveness", color_discrete_sequence=QUAL,
            box=True, points=False,
            labels={"competitiveness": "Race Closeness", "turnout_percentage": "Turnout %"},
            title="Turnout Distribution by Race Closeness",
        )
        fig_vio.update_layout(**cl(
            310, showlegend=False,
            xaxis=dict(tickangle=-15, gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_vio, use_container_width=True)

    # Radar
    sec("📑 Constituency Type Structural Radar")
    from sklearn.preprocessing import MinMaxScaler as MMS

    type_agg = fcd.groupby("ac_type").agg(
        avg_turnout=("turnout_percentage", "mean"),
        avg_electors=("total_electors", "mean"),
        avg_candidates=("ac_total_candidates", "mean"),
        avg_margin=("margin_percentage", "mean"),
    ).reset_index()
    type_lbl = {"GEN": "General", "SC": "Sched. Caste", "ST": "Sched. Tribe", "BL": "Border/LoC"}
    type_agg["label"] = type_agg["ac_type"].map(type_lbl).fillna(type_agg["ac_type"])

    dims = ["avg_turnout", "avg_electors", "avg_candidates", "avg_margin"]
    dim_labels = ["Avg Turnout", "Avg Electors", "Avg Candidates", "Avg Margin"]
    sc = MMS()
    norm = pd.DataFrame(sc.fit_transform(type_agg[dims]), columns=dims)

    fig_radar = go.Figure()
    for i, row in type_agg.iterrows():
        vals = [norm.loc[i, d] for d in dims]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=dim_labels + [dim_labels[0]],
            fill="toself", name=row["label"],
            opacity=0.55, line=dict(color=QUAL[i % len(QUAL)]),
        ))
    fig_radar.update_layout(
        **cl(360, legend_cfg=dict(orientation="h", y=-0.08)),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, gridcolor="#1e293b", linecolor="#1e293b", color="#64748b"),
            angularaxis=dict(linecolor="#1e293b", gridcolor="#1e293b", color="#64748b"),
        ),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    insight(
        "📌 <strong>Structural Insight:</strong> ST (Scheduled Tribe) constituencies outperform "
        "similarly-sized General ones by ~7 pp on average. Constituencies with 16–25 candidates "
        "see ~14 pp lower turnout than those with ≤8 — likely due to vote fragmentation reducing "
        "perceived electoral impact. <strong>Efficiency Champions</strong> serve as best-practice "
        "benchmarks for voter mobilisation strategies."
    )


# ══════════════════════════════════════════════════════════════════
# PAGE 4 — PRIORITISATION & DECISION INTELLIGENCE
# ══════════════════════════════════════════════════════════════════
elif page.startswith("🎯"):
    st.markdown("""
    <div class="page-banner">
      <h1>🎯 Prioritisation &amp; Decision Intelligence</h1>
      <p>Evidence-based constituency prioritisation for targeted intervention in the next election cycle</p>
    </div>""", unsafe_allow_html=True)

    fpf = apply_filter(pf, year_col="latest_year")

    with st.expander("📐 Priority Scoring Methodology", expanded=False):
        st.markdown("""
**Composite Priority Score (0–100)** — higher = greater intervention need

| Component | Weight | Rationale |
|-----------|--------|-----------|
| Low Avg Turnout | **45%** | Primary indicator of structural disengagement |
| Declining Trend (slope) | **30%** | Rate of democratic erosion over time |
| High Volatility (CV) | **25%** | Unpredictable constituency behaviour |

All three components are Min-Max normalised before weighting.
**Risk tiers:** 🔴 High Risk (&gt;66) · 🟡 Moderate Risk (33–66) · 🟢 Low Risk (&lt;33)
        """)

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    high_r = fpf[fpf["risk_tier"] == "High Risk"]
    mod_r  = fpf[fpf["risk_tier"] == "Moderate Risk"]
    kpi_card(k1, f"{len(high_r):,}",                    "High-Risk Constituencies")
    kpi_card(k2, f"{len(mod_r):,}",                     "Moderate-Risk Constituencies")
    kpi_card(k3, f"{fpf['priority_score'].mean():.1f}", "Avg Priority Score")
    kpi_card(k4, f"{fpf['avg_turnout'].quantile(0.10):.1f}%", "Bottom 10% Avg Turnout")

    st.markdown("---")
    col_l, col_r = st.columns([3, 2])

    with col_l:
        sec("Top 30 Constituencies — Immediate Intervention Needed")
        top30 = fpf.nlargest(30, "priority_score")[
            ["ac_name", "state_name", "priority_score", "avg_turnout", "trend_slope", "cv", "risk_tier"]
        ]
        fig_p30 = px.bar(
            top30.sort_values("priority_score"),
            x="priority_score", y="ac_name", orientation="h",
            color="priority_score",
            color_continuous_scale=["#10b981", "#f59e0b", "#ef4444"],
            hover_data=["state_name", "avg_turnout", "trend_slope"],
            labels={"priority_score": "Priority Score", "ac_name": "Constituency"},
        )
        fig_p30.add_vline(
            x=66, line_dash="dot", line_color="#ef4444",
            annotation_text="High Risk threshold",
            annotation_font_color="#ef4444",
        )
        fig_p30.update_layout(**cl(
            600,
            coloraxis_showscale=False,
            yaxis=dict(tickfont=dict(size=9)),
            xaxis=dict(gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_p30, use_container_width=True)

    with col_r:
        sec("State-wise % High-Risk Constituencies")

        state_pct_rows = []
        for sname, grp in fpf.groupby("state_name"):
            n = max(len(grp), 1)
            pct = (grp["risk_tier"] == "High Risk").sum() / n * 100
            state_pct_rows.append({"state_name": sname, "pct_high": pct})
        state_pct_df = (
            pd.DataFrame(state_pct_rows)
            .sort_values("pct_high", ascending=False)
            .head(15)
        )

        fig_sh = px.bar(
            state_pct_df, x="pct_high", y="state_name", orientation="h",
            color="pct_high", color_continuous_scale="Reds",
            labels={"pct_high": "% High-Risk", "state_name": ""},
        )
        fig_sh.update_layout(**cl(
            330,
            coloraxis_showscale=False,
            yaxis=dict(tickfont=dict(size=10)),
            xaxis=dict(gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_sh, use_container_width=True)

        # Risk tier donut
        tier_rename = {
            "High Risk":     "🔴 High",
            "Moderate Risk": "🟡 Moderate",
            "Low Risk":      "🟢 Low",
        }
        tc = fpf["risk_tier"].map(tier_rename).value_counts().reset_index()
        tc.columns = ["tier", "count"]
        fig_donut = px.pie(
            tc, names="tier", values="count",
            color="tier",
            color_discrete_map={
                "🔴 High":     "#ef4444",
                "🟡 Moderate": "#f59e0b",
                "🟢 Low":      "#10b981",
            },
            hole=0.55,
        )
        fig_donut.update_traces(textinfo="percent+label", textfont_size=11)
        fig_donut.update_layout(**cl(260, showlegend=False, title="Risk Tier Distribution"))
        st.plotly_chart(fig_donut, use_container_width=True)

    # Intervention register
    sec("📋 Full Prioritised Intervention Register")
    top_n = st.slider("Show top N constituencies", 10, 100, 25, step=5)
    disp_cols = [
        "ac_name", "state_name", "risk_tier", "priority_score",
        "avg_turnout", "trend_slope", "cv", "n_elections", "latest_year", "ac_type",
    ]
    table = fpf.nlargest(top_n, "priority_score")[disp_cols].copy()
    table.columns = [
        "Constituency", "State", "Risk Tier", "Priority Score",
        "Avg Turnout %", "Trend Slope", "Volatility CV", "Elections", "Latest Year", "Type",
    ]

    def highlight_risk(row):
        if row["Risk Tier"] == "High Risk":
            return ["background-color:rgba(239,68,68,.12)"] * len(row)
        if row["Risk Tier"] == "Moderate Risk":
            return ["background-color:rgba(245,158,11,.08)"] * len(row)
        return [""] * len(row)

    st.dataframe(
        table.style
             .apply(highlight_risk, axis=1)
             .format({
                 "Priority Score": "{:.1f}",
                 "Avg Turnout %":  "{:.1f}%",
                 "Trend Slope":    "{:+.3f}",
                 "Volatility CV":  "{:.1f}%",
             }),
        use_container_width=True, hide_index=True,
    )

    # Strategic clusters
    sec("🗂️ Strategic Intervention Clusters")
    c1, c2, c3 = st.columns(3)

    clA = fpf[(fpf["avg_turnout"] < 60) & (fpf["trend_slope"].fillna(0) < -0.5)]
    clB = fpf[fpf["avg_turnout"].between(60, 72) & (fpf["cv"] > 10)]
    clC = fpf[
        (fpf["total_electors"].fillna(0) > fpf["total_electors"].fillna(0).quantile(0.70)) &
        (fpf["avg_turnout"] < fpf["avg_turnout"].median())
    ]

    with c1:
        st.markdown(
            f'<div class="alert-red"><strong>🔴 Cluster A — Crisis Zones</strong><br>'
            f'<b>{len(clA)}</b> constituencies: avg turnout &lt;60% AND declining trend.<br>'
            f'<em>→ Immediate mobilisation campaigns, booth access, community trust.</em></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="alert-amber"><strong>🟡 Cluster B — Volatile Middle</strong><br>'
            f'<b>{len(clB)}</b> constituencies: moderate turnout but high variability.<br>'
            f'<em>→ Sustained civic engagement, cycle-independent outreach.</em></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="alert-green"><strong>🟢 Cluster C — Scale Challenge</strong><br>'
            f'<b>{len(clC)}</b> large constituencies underperforming on turnout.<br>'
            f'<em>→ More booths, voter-ID drives, last-mile transport.</em></div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════
# PAGE 5 — FORWARD-LOOKING ANALYTICS
# ══════════════════════════════════════════════════════════════════
elif page.startswith("🔮"):
    st.markdown("""
    <div class="page-banner">
      <h1>🔮 Forward-Looking Analytics</h1>
      <p>Predictive risk models, early-warning indicators, and what-if scenario intelligence</p>
    </div>""", unsafe_allow_html=True)

    fpf = apply_filter(pf,       year_col="latest_year")
    fcd = apply_filter(const_df)

    tab1, tab2, tab3 = st.tabs(["📉 At-Risk Forecast", "🚦 Early Warning", "📊 Scenario Analysis"])

    # ── Tab 1 ──────────────────────────────────────────────────
    with tab1:
        proj = fpf.dropna(subset=["latest_turnout", "trend_slope", "latest_year"]).copy()
        proj["projected_turnout"] = (
            proj["latest_turnout"] + proj["trend_slope"] * 5
        ).clip(lower=0, upper=100)
        proj["delta_pp"] = proj["projected_turnout"] - proj["latest_turnout"]
        proj["at_risk"]  = proj["projected_turnout"] < 55

        k1, k2, k3, k4 = st.columns(4)
        kpi_card(k1, f"{int(proj['at_risk'].sum()):,}",          "Constituencies Projected <55%")
        kpi_card(k2, f"{proj['projected_turnout'].mean():.1f}%", "Avg Projected Turnout")
        kpi_card(k3, f"{proj['delta_pp'].min():.1f}pp",          "Worst Projected Drop", neg=True)
        kpi_card(k4, f"{proj[proj['at_risk']]['state_name'].nunique()}", "States with At-Risk Const.")

        st.markdown("---")
        c_l, c_r = st.columns(2)

        with c_l:
            sec("Current vs Projected Turnout (Next Cycle ≈ +5 yrs)")
            fig_proj = go.Figure()
            fig_proj.add_trace(go.Scatter(
                x=proj["latest_turnout"],
                y=proj["projected_turnout"],
                mode="markers",
                marker=dict(
                    color=proj["delta_pp"],
                    colorscale="RdYlGn", cmin=-15, cmax=15,
                    size=6, opacity=0.55,
                    colorbar=dict(
                        title="Δ pp",
                        tickfont=dict(color="#94a3b8"),
                        titlefont=dict(color="#94a3b8"),
                    ),
                ),
                text=proj["ac_name"] + " (" + proj["state_name"] + ")",
                hovertemplate="%{text}<br>Current: %{x:.1f}%<br>Projected: %{y:.1f}%<extra></extra>",
            ))
            fig_proj.add_trace(go.Scatter(
                x=[30, 100], y=[30, 100],
                mode="lines", line=dict(color="#475569", dash="dot"),
                name="No change",
            ))
            fig_proj.add_hline(
                y=55, line_dash="dash", line_color="#ef4444",
                annotation_text="55% alert threshold",
                annotation_font_color="#ef4444",
            )
            fig_proj.update_layout(**cl(
                390,
                legend_cfg=dict(orientation="h", y=1.02),
                xaxis=dict(title="Current Turnout %", gridcolor="#1e293b"),
                yaxis=dict(title="Projected Turnout %", gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_proj, use_container_width=True)

        with c_r:
            sec("State-wise Projected Turnout Change")
            sp_rows = []
            for sname, grp in proj.groupby("state_name"):
                sp_rows.append({
                    "state_name": sname,
                    "curr": grp["latest_turnout"].mean(),
                    "proj": grp["projected_turnout"].mean(),
                })
            sp = pd.DataFrame(sp_rows)
            sp["delta"] = sp["proj"] - sp["curr"]
            sp = sp.sort_values("delta")

            fig_delta = go.Figure(go.Bar(
                x=sp["delta"],
                y=sp["state_name"],
                orientation="h",
                marker_color=np.where(sp["delta"] < 0, "#ef4444", "#10b981"),
                text=sp["delta"].map(lambda v: f"{v:+.1f}pp"),
                textposition="outside",
                textfont=dict(size=9, color="#94a3b8"),
            ))
            fig_delta.add_vline(x=0, line_color="#475569")
            fig_delta.update_layout(**cl(
                390,
                xaxis=dict(title="Projected Change (pp)", gridcolor="#1e293b"),
                yaxis=dict(tickfont=dict(size=9)),
            ))
            st.plotly_chart(fig_delta, use_container_width=True)

        sec("At-Risk Constituencies — Urgency Table")
        ar = proj[proj["at_risk"]].nsmallest(20, "projected_turnout")[
            ["ac_name", "state_name", "latest_turnout", "projected_turnout",
             "delta_pp", "trend_slope", "priority_score"]
        ]
        ar.columns = ["Constituency", "State", "Current %", "Projected %",
                      "Δ pp", "Trend Slope", "Priority Score"]
        st.dataframe(
            ar.style
              .background_gradient(subset=["Projected %"], cmap="Reds_r")
              .format({
                  "Current %":     "{:.1f}%",
                  "Projected %":   "{:.1f}%",
                  "Δ pp":          "{:+.1f}",
                  "Trend Slope":   "{:+.3f}",
                  "Priority Score":"{:.1f}",
              }),
            use_container_width=True, hide_index=True,
        )

    # ── Tab 2 ──────────────────────────────────────────────────
    with tab2:
        sec("🚦 Early Warning Indicator Dashboard")
        insight("Monitor these indicators 12–18 months before election day to trigger proactive interventions.")

        indicators = [
            ("📉 Sustained Turnout Decline",
             "Turnout slope &lt; −1.5 pp/cycle over 2+ consecutive elections",
             "red", "High",
             "Trigger SVEEP outreach campaigns immediately"),
            ("🏙️ Very Large Electorate",
             "Electors &gt; 300,000 with below-average turnout",
             "red", "High",
             "Deploy additional booths and transport support"),
            ("🌐 SC/ST Underperformance",
             "SC/ST constituencies &gt;10 pp below state average turnout",
             "red", "High",
             "Community engagement and local leader mobilisation"),
            ("🗳️ Candidate Count Surge",
             "&gt;25 candidates registered — vote fragmentation risk",
             "amber", "Medium",
             "Voter education drives on effective vote"),
            ("📊 High Turnout Volatility",
             "CV &gt; 15% across 3+ cycles — exogenous shock pattern",
             "amber", "Medium",
             "Investigate local factors; deploy on-ground teams"),
            ("⚡ Electorate Growth Spike",
             "Electorate change &gt;+15% vs prior cycle (dilution risk)",
             "green", "Low",
             "Validate registrations; update booth infrastructure"),
            ("🏳️ Persistent Close Races",
             "Average margin &lt;3% consistently — integrity risk",
             "green", "Low",
             "Enhance security; ensure impartial tabulation"),
        ]

        for name, desc, color, sev, action in indicators:
            st.markdown(
                f'<div class="alert-{color}">'
                f'<strong>{name}</strong>'
                f'<span style="opacity:.65;font-size:.78rem;"> [{sev} Priority]</span><br>'
                f'{desc}<br><em>→ {action}</em></div>',
                unsafe_allow_html=True,
            )

        sec("Live Warning Snapshot by State")
        idf = fpf.copy()
        idf["flag_decline"]  = idf["trend_slope"].fillna(0) < -1.5
        idf["flag_volatile"] = idf["cv"] > 15
        idf["flag_large"]    = (
            (idf["total_electors"].fillna(0) > 300_000) &
            (idf["avg_turnout"] < idf["avg_turnout"].median())
        )

        flag_rows = []
        for sname, grp in idf.groupby("state_name"):
            flag_rows.append({
                "state_name":   sname,
                "Declining":    int(grp["flag_decline"].sum()),
                "Volatile":     int(grp["flag_volatile"].sum()),
                "Large+Low":    int(grp["flag_large"].sum()),
            })
        flag_agg = (
            pd.DataFrame(flag_rows)
            .assign(total=lambda d: d["Declining"] + d["Volatile"] + d["Large+Low"])
            .sort_values("total", ascending=False)
            .head(15)
        )
        melted = flag_agg.melt(
            id_vars="state_name",
            value_vars=["Declining", "Volatile", "Large+Low"],
            var_name="Warning", value_name="Count",
        )
        fig_snap = px.bar(
            melted, x="state_name", y="Count", color="Warning",
            color_discrete_map={
                "Declining":  "#ef4444",
                "Volatile":   "#f59e0b",
                "Large+Low":  "#8b5cf6",
            },
            labels={"Count": "# Constituencies Flagged", "state_name": ""},
            barmode="stack",
        )
        fig_snap.update_layout(**cl(
            310,
            legend_cfg=dict(orientation="h", y=1.02),
            xaxis=dict(tickangle=-35, gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
        ))
        st.plotly_chart(fig_snap, use_container_width=True)

    # ── Tab 3 ──────────────────────────────────────────────────
    with tab3:
        sec("📊 What-If Scenario Modeller")
        insight("Adjust the controls to see how targeted interventions translate into additional voter participation.")

        sc_col, res_col = st.columns([1, 2])

        # Pre-compute base votes once
        base_votes  = (fpf["avg_turnout"] / 100 * fpf["total_electors"].fillna(200_000)).sum()
        total_elect = fpf["total_electors"].fillna(200_000).sum()
        baseline    = fpf["avg_turnout"].mean()

        n_high = int((fpf["risk_tier"] == "High Risk").sum())
        n_hi_mod = int(fpf["risk_tier"].isin(["High Risk", "Moderate Risk"]).sum())

        with sc_col:
            lift_pp   = st.slider("Turnout Lift (pp)", 1, 20, 5)
            scope_opt = st.selectbox(
                "Intervention Scope",
                ["Top 50 High-Risk", "Top 100 High-Risk",
                 "All High-Risk", "All High + Moderate Risk"],
            )
            scope_n = {
                "Top 50 High-Risk":          50,
                "Top 100 High-Risk":         100,
                "All High-Risk":             n_high,
                "All High + Moderate Risk":  n_hi_mod,
            }[scope_opt]

            target      = fpf.nlargest(scope_n, "priority_score")
            extra_votes = (target["total_electors"].fillna(200_000) * lift_pp / 100).sum()
            new_turnout = (base_votes + extra_votes) / total_elect * 100

            st.markdown(f"""
            <br>
            <div class="kpi-card" style="text-align:center;margin-bottom:12px;">
              <div class="kpi-value" style="font-size:1.65rem;">{extra_votes / 1e6:.2f}M</div>
              <div class="kpi-label">Additional Votes Mobilised</div>
            </div>
            <div class="kpi-card" style="text-align:center;">
              <div class="kpi-value" style="font-size:1.65rem;">{new_turnout:.2f}%</div>
              <div class="kpi-label">New Projected Avg Turnout</div>
              <div class="kpi-delta">&#9650; {new_turnout - baseline:.2f}pp vs baseline</div>
            </div>""", unsafe_allow_html=True)

        with res_col:
            # Scenario curves
            rows = []
            for lp in range(1, 21):
                for slabel, sn in [
                    ("Top 50",  50),
                    ("Top 100", 100),
                    ("All High-Risk", n_high),
                ]:
                    tgt = fpf.nlargest(sn, "priority_score")
                    ev  = (tgt["total_electors"].fillna(200_000) * lp / 100).sum()
                    nt  = (base_votes + ev) / total_elect * 100
                    rows.append({"Lift (pp)": lp, "Scope": slabel, "New Turnout %": round(nt, 2)})

            sc_df = pd.DataFrame(rows)
            fig_sc = px.line(
                sc_df, x="Lift (pp)", y="New Turnout %", color="Scope",
                markers=True,
                color_discrete_sequence=["#3b82f6", "#8b5cf6", "#14b8a6"],
            )
            fig_sc.add_hline(
                y=baseline, line_dash="dot", line_color="#475569",
                annotation_text=f"Baseline {baseline:.1f}%",
                annotation_font_color="#94a3b8",
            )
            fig_sc.update_layout(**cl(
                310,
                legend_cfg=dict(orientation="h", y=1.02),
                title="Scenario: Projected Impact of Interventions",
                xaxis=dict(title="Turnout Lift (pp)", gridcolor="#1e293b"),
                yaxis=dict(title="Projected Avg Turnout %", gridcolor="#1e293b"),
            ))
            st.plotly_chart(fig_sc, use_container_width=True)

            # Heatmap
            sec("State Turnout Trajectory Heatmap (Historical)")
            pivot_h = (
                fcd.groupby(["state_name", "year"])["turnout_percentage"]
                .mean()
                .reset_index()
                .pivot(index="state_name", columns="year", values="turnout_percentage")
                .round(1)
            )
            fig_heat = px.imshow(
                pivot_h,
                color_continuous_scale="RdYlGn",
                zmin=45, zmax=95, aspect="auto",
                labels=dict(color="Turnout %"),
            )
            fig_heat.update_layout(**cl(
                380,
                xaxis=dict(title="Year"),
                yaxis=dict(title="", tickfont=dict(size=9)),
                coloraxis_colorbar=dict(
                    tickfont=dict(color="#94a3b8"),
                    titlefont=dict(color="#94a3b8"),
                ),
            ))
            st.plotly_chart(fig_heat, use_container_width=True)

    insight(
        "📌 <strong>Forward Summary:</strong> Statistical modelling flags constituencies with "
        "persistent decline (slope &lt; −1.5 pp/cycle) as highest-risk. "
        "A targeted <strong>+5 pp lift</strong> across the top 100 high-risk constituencies "
        "can mobilise an estimated <strong>2–4 million additional voters</strong> nationally. "
        "Early monitoring of electorate growth, candidate count spikes, and consecutive turnout "
        "drops — activated 12–18 months pre-election — can prevent democratic erosion."
    )

# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:28px 0 12px;color:#334155;font-size:.73rem;">
  DataDash Elections Intelligence &nbsp;·&nbsp; IIM Shillong Case Study
  &nbsp;·&nbsp; India Assembly Elections 2009–2021<br>
  Built with Streamlit &amp; Plotly &nbsp;·&nbsp; Data: Election Commission of India
</div>""", unsafe_allow_html=True)