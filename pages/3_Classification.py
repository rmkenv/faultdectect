import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from shared import render_sidebar, load_pipeline

st.set_page_config(page_title="Fault Classification", page_icon="🔍", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem}</style>", unsafe_allow_html=True)

cfg = render_sidebar()

st.title("Fault classification")
st.caption("Rule-based classification of each fault event by its temporal and weather signature")

r = load_pipeline(cfg)
if r is None:
    st.info("Upload a CSV or switch to demo buildings to begin.")
    st.stop()

df              = r["df"]
faults          = r["faults"]
classifications = r["classifications"]
k               = r["k"]
rate            = r["rate"]

if not faults:
    st.info("No fault events detected. Lower k in the sidebar to flag more events.")
    st.stop()

TYPE_COLORS = {
    "HVAC setpoint drift":    ("#185FA5", "rgba(55,138,221,0.12)"),
    "Scheduling error":       ("#854F0B", "rgba(239,159,39,0.15)"),
    "Equipment degradation":  ("#3B6D11", "rgba(99,153,34,0.12)"),
    "Controls / sensor fault":("#A32D2D", "rgba(226,75,74,0.12)"),
    "Unknown":                ("#5F5E5A", "rgba(136,135,128,0.12)"),
}

FAULT_ICONS = {
    "HVAC setpoint drift":    "🌡️",
    "Scheduling error":       "🕐",
    "Equipment degradation":  "⚙️",
    "Controls / sensor fault":"📡",
    "Unknown":                "❓",
}

# ── Summary distribution ───────────────────────────────────────────────────────
type_counts = {}
for cl in classifications:
    type_counts[cl.fault_type] = type_counts.get(cl.fault_type, 0) + 1

col_summary, col_chart = st.columns([1, 2])

with col_summary:
    st.subheader("Fault type distribution")
    for ftype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        color, bg = TYPE_COLORS.get(ftype, ("#5F5E5A", "rgba(136,135,128,0.1)"))
        icon = FAULT_ICONS.get(ftype, "❓")
        st.markdown(
            f"""<div style="display:flex;align-items:center;gap:12px;padding:10px 14px;
            background:{bg};border-radius:8px;margin-bottom:8px;">
            <span style="font-size:18px">{icon}</span>
            <div style="flex:1">
              <div style="font-size:14px;font-weight:500;color:{color}">{ftype}</div>
              <div style="font-size:12px;color:#888">{count} event{'s' if count > 1 else ''}</div>
            </div></div>""",
            unsafe_allow_html=True,
        )

with col_chart:
    st.subheader("Confidence by event")
    bar_labels = [f"Fault {i+1}" for i in range(len(classifications))]
    bar_colors = [TYPE_COLORS.get(cl.fault_type, ("#888", ""))[0] for cl in classifications]
    fig = go.Figure(go.Bar(
        x=bar_labels,
        y=[round(cl.confidence, 2) for cl in classifications],
        marker_color=bar_colors,
        text=[f"{cl.confidence:.0%}" for cl in classifications],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Confidence: %{y:.0%}<extra></extra>",
    ))
    fig.update_layout(
        height=260, margin=dict(t=20, b=40, l=50, r=20),
        yaxis=dict(title="Confidence", tickformat=".0%", range=[0, 1.15],
                   showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
        xaxis=dict(showgrid=False),
        plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12), showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Per-fault detail cards ─────────────────────────────────────────────────────
st.subheader("Fault event detail")

for idx, (f, cl) in enumerate(zip(faults, classifications)):
    color, bg = TYPE_COLORS.get(cl.fault_type, ("#5F5E5A", "rgba(136,135,128,0.1)"))
    icon  = FAULT_ICONS.get(cl.fault_type, "❓")
    start = df["date"].iloc[f["start"]].strftime("%b %d, %Y")
    end_d = df["date"].iloc[f["end"]].strftime("%b %d, %Y")
    dur   = f["end"] - f["start"] + 1
    waste = sum(
        max(0, min((df.iloc[i].energy - df.iloc[i].predicted) / max(df.iloc[i].predicted, 1), 0.6))
        * df.iloc[i].energy for i in range(f["start"], f["end"] + 1)
    )

    with st.expander(f"{icon}  Fault {idx+1} — {cl.fault_type}  ·  {start}  ·  {dur} days  ·  ${round(waste*rate):,} waste", expanded=idx == 0):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Type",       cl.fault_type)
        c2.metric("Confidence", f"{cl.confidence:.0%}")
        c3.metric("Onset",      cl.onset_speed.title())
        c4.metric("Residuals",  cl.residual_volatility.title())

        st.markdown(f"**Recommended action:** {cl.recommended_action}")

        st.markdown("**Evidence:**")
        for ev in cl.evidence:
            st.markdown(f"- {ev}")

        # Energy chart for this fault window with context
        ctx_start = max(0, f["start"] - 14)
        ctx_end   = min(len(df) - 1, f["end"] + 14)
        slice_df  = df.iloc[ctx_start:ctx_end + 1]

        fig_f = go.Figure()
        fig_f.add_vrect(
            x0=df["date"].iloc[f["start"]], x1=df["date"].iloc[f["end"]],
            fillcolor=bg, line_width=0,
        )
        fig_f.add_trace(go.Scatter(
            x=slice_df["date"], y=slice_df["energy"].round(0),
            mode="lines", name="Actual", line=dict(color="#888780", width=1.2),
        ))
        fig_f.add_trace(go.Scatter(
            x=slice_df["date"], y=slice_df["predicted"].round(0),
            mode="lines", name="Baseline", line=dict(color=color, width=1.5, dash="dot"),
        ))
        fig_f.update_layout(
            height=200, margin=dict(t=10, b=30, l=50, r=10),
            xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
            yaxis=dict(title="kWh", showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
            legend=dict(font=dict(size=11), orientation="h", yanchor="bottom", y=1.01, x=0),
            plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
        )
        st.plotly_chart(fig_f, use_container_width=True)

st.divider()
with st.expander("About the classification method"):
    st.markdown("""
Each fault is classified using a **rule-based scoring system** that extracts features from the fault's temporal signature:

| Feature | How it's computed | What it indicates |
|---------|------------------|------------------|
| Onset speed | CUSUM rise rate in first 7 days | Abrupt = scheduling/override; gradual = drift/wear |
| Weather sensitivity Δ | OLS slope during fault vs baseline | Large increase = HVAC-related; flat = scheduling |
| Residual volatility | CV of residuals during fault | High volatility = sensor/controls issue |
| Excess magnitude | Mean % above predicted baseline | Severity proxy |

No labeled training data is required — thresholds are derived from ASHRAE RP-1312 fault signatures.
For higher accuracy, replace with a trained RandomForest on your own labeled fault history.
""")
