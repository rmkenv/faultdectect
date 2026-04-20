import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from shared import render_sidebar, load_pipeline

st.set_page_config(page_title="Early Warning", page_icon="🔔", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem}</style>", unsafe_allow_html=True)

cfg = render_sidebar()

st.title("Early warning — fault probability")
st.caption("Rolling fault probability score combining CUSUM level, slope, and EWMA of residuals")

r = load_pipeline(cfg)
if r is None:
    st.info("Upload a CSV or switch to demo buildings to begin.")
    st.stop()

df          = r["df"]
fault_prob  = r["fault_prob"]
fault_days  = r["fault_days"]
faults      = r["faults"]
early_warns = r["early_warns"]
k           = r["k"]

WARN_THRESH = 0.60
ALERT_THRESH = 0.80

# ── KPIs ──────────────────────────────────────────────────────────────────────
days_in_warning = int((fault_prob >= WARN_THRESH).sum())
days_confirmed  = len(fault_days)
lead_times      = [
    row["Days before fault"] for _, row in early_warns.iterrows()
    if isinstance(row["Days before fault"], (int, float))
] if not early_warns.empty else []
avg_lead = f"{np.mean(lead_times):.0f} days" if lead_times else "—"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Warning days flagged",   days_in_warning)
c2.metric("Confirmed fault days",   days_confirmed)
c3.metric("Avg lead time",          avg_lead, help="Days of warning before confirmed fault")
c4.metric("Warning threshold",      f"{WARN_THRESH:.0%}")

st.divider()

# ── Probability chart ─────────────────────────────────────────────────────────
st.subheader("Daily fault probability score")

fig = go.Figure()

fig.add_hrect(y0=ALERT_THRESH, y1=1.0,
              fillcolor="rgba(226,75,74,0.07)", line_width=0)
fig.add_hrect(y0=WARN_THRESH, y1=ALERT_THRESH,
              fillcolor="rgba(186,117,23,0.07)", line_width=0)

fig.add_hline(y=ALERT_THRESH, line_dash="dash", line_color="#A32D2D", line_width=1.0,
              annotation_text="alert (0.80)", annotation_position="right",
              annotation_font_size=10, annotation_font_color="#A32D2D")
fig.add_hline(y=WARN_THRESH, line_dash="dash", line_color="#BA7517", line_width=1.0,
              annotation_text="warning (0.60)", annotation_position="right",
              annotation_font_size=10, annotation_font_color="#BA7517")

for f in faults:
    fig.add_vrect(
        x0=df["date"].iloc[f["start"]], x1=df["date"].iloc[f["end"]],
        fillcolor="rgba(226,75,74,0.12)", line_width=0,
        annotation_text="confirmed fault", annotation_position="top left",
        annotation_font_size=9, annotation_font_color="#A32D2D",
    )

warning_mask = fault_prob >= WARN_THRESH
normal_mask  = ~warning_mask

fig.add_trace(go.Scatter(
    x=df["date"][normal_mask], y=np.round(fault_prob[normal_mask], 3),
    mode="lines", name="Normal",
    line=dict(color="#378ADD", width=1.5),
    hovertemplate="<b>%{x|%b %d}</b><br>Prob: %{y:.1%}<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=df["date"][warning_mask], y=np.round(fault_prob[warning_mask], 3),
    mode="markers", name="Warning zone",
    marker=dict(color="#BA7517", size=5, symbol="circle"),
    hovertemplate="<b>%{x|%b %d}</b><br>Prob: %{y:.1%}<extra>Warning</extra>",
))

fig.update_layout(
    height=320, margin=dict(t=10, b=40, l=60, r=80),
    xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
    yaxis=dict(title="Fault probability", showgrid=True,
               gridcolor="rgba(136,135,128,0.15)", tickformat=".0%", range=[0, 1.05]),
    legend=dict(font=dict(size=11), orientation="h", yanchor="bottom", y=1.01, x=0),
    plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
)
st.plotly_chart(fig, use_container_width=True)

# ── CUSUM + probability dual view ─────────────────────────────────────────────
st.subheader("CUSUM score vs fault probability")
st.caption("CUSUM (blue) lags; probability slope (amber) is the leading signal.")

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=df["date"], y=df["cusum"].round(2) / max(df["cusum"].max(), 1),
    mode="lines", name="CUSUM (normalized)",
    line=dict(color="#378ADD", width=1.5),
    hovertemplate="<b>%{x|%b %d}</b><br>CUSUM norm: %{y:.2f}<extra></extra>",
))
fig2.add_trace(go.Scatter(
    x=df["date"], y=np.round(fault_prob, 3),
    mode="lines", name="Fault probability",
    line=dict(color="#BA7517", width=1.8),
    hovertemplate="<b>%{x|%b %d}</b><br>Prob: %{y:.1%}<extra></extra>",
))
fig2.update_layout(
    height=240, margin=dict(t=10, b=40, l=60, r=20),
    xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
    yaxis=dict(title="Score (0–1)", showgrid=True, gridcolor="rgba(136,135,128,0.15)",
               tickformat=".0%", range=[0, 1.05]),
    legend=dict(font=dict(size=11), orientation="h", yanchor="bottom", y=1.01, x=0),
    plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
)
st.plotly_chart(fig2, use_container_width=True)

# ── Early warning events table ────────────────────────────────────────────────
st.subheader("Early warning events")
if early_warns.empty:
    st.info("No pre-fault warning periods detected at the current threshold.")
else:
    st.dataframe(early_warns, use_container_width=True, hide_index=True)

st.divider()
with st.expander("How is fault probability calculated?"):
    st.markdown("""
The probability score combines three signals via a logistic (sigmoid) function:

| Signal | Weight | What it captures |
|--------|--------|-----------------|
| CUSUM level / k | 1.8× | How close to threshold the score is |
| CUSUM slope (14-day) | 1.2× | Rate of accumulation — rising fast = early warning |
| EWMA of residuals (7-day) | 0.8× | Persistent recent excess above baseline |

The combined logit is smoothed with a 3-day rolling average to reduce day-to-day noise.
A score above **0.60** is a warning; above **0.80** is a high-confidence alert.
""")
