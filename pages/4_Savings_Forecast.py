import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from shared import render_sidebar, load_pipeline

st.set_page_config(page_title="Savings Forecast", page_icon="💰", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem}</style>", unsafe_allow_html=True)

cfg = render_sidebar()

st.title("Savings potential forecast")
st.caption("Cumulative cost projection · fix-now vs continue scenarios · remediation payback")

r = load_pipeline(cfg)
if r is None:
    st.info("Upload a CSV or switch to demo buildings to begin.")
    st.stop()

sv   = r["savings"]
rate = r["rate"]

# ── KPIs ──────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Waste cost to date",        f"${sv.waste_cost_to_date:,.0f}")
c2.metric("Projected annual waste",    f"${sv.projected_annual_waste_cost:,.0f}")
c3.metric("Savings if fixed today",    f"${sv.savings_if_fixed_cost:,.0f}")
c4.metric("Daily waste run rate",      f"${sv.daily_waste_cost * 1000:.0f}" if sv.daily_waste_cost < 1
          else f"${sv.daily_waste_cost:,.2f}")

st.divider()

# ── Cumulative cost chart ──────────────────────────────────────────────────────
st.subheader("Cumulative energy cost — three scenarios")

ts = sv.cumulative_ts
hist = ts[~ts["is_projected"]]
proj = ts[ts["is_projected"]]

last_hist_date = hist["date"].iloc[-1] if not hist.empty else ts["date"].iloc[-1]

fig = go.Figure()

# Historical actual
fig.add_trace(go.Scatter(
    x=hist["date"], y=(hist["actual_cum"] / 1000).round(2),
    mode="lines", name="Actual (historical)",
    line=dict(color="#888780", width=1.5),
    hovertemplate="<b>%{x|%b %d}</b><br>Actual: $%{y:,.1f}k<extra></extra>",
))

# Historical baseline
fig.add_trace(go.Scatter(
    x=hist["date"], y=(hist["baseline_cum"] / 1000).round(2),
    mode="lines", name="Baseline (no faults)",
    line=dict(color="#378ADD", width=1.5, dash="dot"),
    hovertemplate="<b>%{x|%b %d}</b><br>Baseline: $%{y:,.1f}k<extra></extra>",
))

if not proj.empty:
    # Projection: faults continue
    fig.add_trace(go.Scatter(
        x=pd.concat([pd.Series([last_hist_date]), proj["date"]]),
        y=pd.concat([pd.Series([hist["actual_cum"].iloc[-1] / 1000]),
                     (proj["actual_cum"] / 1000)]).round(2),
        mode="lines", name="Projected (faults continue)",
        line=dict(color="#E24B4A", width=2, dash="dash"),
        hovertemplate="<b>%{x|%b %d}</b><br>If unchanged: $%{y:,.1f}k<extra></extra>",
    ))

    # Projection: fixed today
    fig.add_trace(go.Scatter(
        x=pd.concat([pd.Series([last_hist_date]), proj["date"]]),
        y=pd.concat([pd.Series([hist["actual_cum"].iloc[-1] / 1000]),
                     (proj["fixed_cum"] / 1000)]).round(2),
        mode="lines", name="Projected (fixed today)",
        line=dict(color="#1D9E75", width=2, dash="dash"),
        hovertemplate="<b>%{x|%b %d}</b><br>If fixed: $%{y:,.1f}k<extra></extra>",
    ))

    fig.add_vline(x=str(last_hist_date), line_dash="dash", line_color="#BA7517",
                  annotation_text="today", annotation_position="top right",
                  annotation_font_size=11, annotation_font_color="#BA7517")

fig.update_layout(
    height=360, margin=dict(t=10, b=40, l=70, r=20),
    xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
    yaxis=dict(title="Cumulative cost ($k)", showgrid=True,
               gridcolor="rgba(136,135,128,0.15)", tickprefix="$", ticksuffix="k"),
    legend=dict(font=dict(size=11), orientation="h", yanchor="bottom", y=1.01, x=0),
    plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# ── Daily waste run rate ───────────────────────────────────────────────────────
st.subheader("Daily waste over time")

df = r["df"]
fault_days = r["fault_days"]
daily_waste = np.array([
    max(0, min((df.iloc[i].energy - df.iloc[i].predicted) / max(df.iloc[i].predicted, 1), 0.6))
    * df.iloc[i].energy * rate if i in fault_days else 0.0
    for i in range(len(df))
])

fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=df["date"], y=np.round(daily_waste, 2),
    name="Daily waste cost",
    marker_color=["#E24B4A" if w > 0 else "rgba(136,135,128,0.2)" for w in daily_waste],
    hovertemplate="<b>%{x|%b %d}</b><br>Waste: $%{y:,.2f}<extra></extra>",
))
fig2.update_layout(
    height=220, margin=dict(t=10, b=40, l=60, r=20),
    xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
    yaxis=dict(title="Waste cost ($/day)", showgrid=True,
               gridcolor="rgba(136,135,128,0.15)", tickprefix="$"),
    showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
    bargap=0.1,
)
st.plotly_chart(fig2, use_container_width=True)

# ── Payback table ─────────────────────────────────────────────────────────────
st.subheader("Remediation payback analysis")
st.caption(f"Based on projected annual waste of ${sv.projected_annual_waste_cost:,.0f}. "
           "Adjust electricity rate and building size in sidebar to refine.")

payback_df = pd.DataFrame(sv.payback_scenarios)

def style_roi(val):
    try:
        v = float(val.replace("%", "").replace("+", ""))
        if v > 100:   return "color:#3B6D11;font-weight:500"
        if v > 0:     return "color:#639922"
        return "color:#A32D2D"
    except Exception:
        return ""

def style_payback(val):
    try:
        months = float(val.split(" ")[0])
        if months <= 6:   return "color:#3B6D11;font-weight:500"
        if months <= 18:  return "color:#639922"
        if months <= 36:  return "color:#BA7517"
        return "color:#A32D2D"
    except Exception:
        return ""

styled = payback_df.style\
    .applymap(style_roi,     subset=["1-yr ROI"])\
    .applymap(style_payback, subset=["Simple payback"])
st.dataframe(styled, use_container_width=True, hide_index=True)

st.caption(
    "Payback calculated as: remediation cost ÷ projected annual waste savings. "
    "Assumes faults recur at historical frequency without intervention. "
    "Actual savings depend on fault root cause and remediation effectiveness."
)
