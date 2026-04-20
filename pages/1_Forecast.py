import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from shared import render_sidebar, load_pipeline

st.set_page_config(page_title="Energy Forecast", page_icon="📈", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem}</style>", unsafe_allow_html=True)

cfg = render_sidebar()

st.title("Energy forecast")
st.caption("Prophet model trained on weather-normalized baseline periods · excludes fault windows")

r = load_pipeline(cfg)
if r is None:
    st.info("Upload a CSV or switch to demo buildings to begin.")
    st.stop()

df   = r["df"]
fc   = r["forecast"]
rate = r["rate"]

forecast_df = fc["forecast_df"]
last_date   = fc["last_date"]
horizon     = fc["horizon_days"]

# ── KPIs ──────────────────────────────────────────────────────────────────────
hist_fc   = forecast_df[forecast_df["ds"] <= pd.Timestamp(last_date)]
future_fc = forecast_df[forecast_df["ds"] >  pd.Timestamp(last_date)]

projected_kwh  = float(future_fc["yhat"].clip(lower=0).sum())
projected_cost = projected_kwh * rate
avg_daily      = float(future_fc["yhat"].clip(lower=0).mean())

c1, c2, c3 = st.columns(3)
c1.metric(f"Projected kWh (next {horizon}d)", f"{projected_kwh:,.0f}")
c2.metric(f"Projected cost (next {horizon}d)", f"${projected_cost:,.0f}")
c3.metric("Avg daily forecast",               f"{avg_daily:,.0f} kWh")

st.divider()

# ── Forecast chart ────────────────────────────────────────────────────────────
st.subheader(f"Daily energy forecast — next {horizon} days")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=forecast_df["ds"], y=forecast_df["yhat_upper"].round(0),
    mode="lines", line=dict(width=0), showlegend=False,
    hoverinfo="skip", name="Upper CI",
))
fig.add_trace(go.Scatter(
    x=forecast_df["ds"], y=forecast_df["yhat_lower"].round(0).clip(lower=0),
    mode="lines", line=dict(width=0), showlegend=True,
    fill="tonexty", fillcolor="rgba(55,138,221,0.12)",
    name="90% confidence interval",
))
fig.add_trace(go.Scatter(
    x=df["date"], y=df["energy"].round(0),
    mode="lines", name="Actual",
    line=dict(color="#888780", width=1.0),
    hovertemplate="<b>%{x|%b %d}</b><br>Actual: %{y:,.0f} kWh<extra></extra>",
))

hist_mask = forecast_df["ds"] <= pd.Timestamp(last_date)
fig.add_trace(go.Scatter(
    x=forecast_df.loc[hist_mask, "ds"],
    y=forecast_df.loc[hist_mask, "yhat"].round(0).clip(lower=0),
    mode="lines", name="Fitted baseline",
    line=dict(color="#378ADD", width=1.5, dash="dot"),
    hovertemplate="<b>%{x|%b %d}</b><br>Fitted: %{y:,.0f} kWh<extra></extra>",
))

proj_mask = forecast_df["ds"] > pd.Timestamp(last_date)
fig.add_trace(go.Scatter(
    x=forecast_df.loc[proj_mask, "ds"],
    y=forecast_df.loc[proj_mask, "yhat"].round(0).clip(lower=0),
    mode="lines", name=f"Forecast (+{horizon}d)",
    line=dict(color="#1D9E75", width=2),
    hovertemplate="<b>%{x|%b %d}</b><br>Forecast: %{y:,.0f} kWh<extra></extra>",
))

fig.add_vline(x=str(last_date), line_dash="dash", line_color="#BA7517",
              annotation_text="today", annotation_position="top right",
              annotation_font_size=11, annotation_font_color="#BA7517")

fig.update_layout(
    height=380, margin=dict(t=10, b=40, l=60, r=20),
    xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
    yaxis=dict(title="Daily energy (kWh)", showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
    legend=dict(font=dict(size=11), orientation="h", yanchor="bottom", y=1.01, x=0),
    plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# ── Seasonality decomposition ─────────────────────────────────────────────────
st.subheader("Seasonal decomposition")
st.caption("Prophet decomposes the trend, yearly seasonality, and degree-day regressors independently.")

col_l, col_r = st.columns(2)

with col_l:
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=forecast_df["ds"], y=forecast_df["trend"].round(1),
        mode="lines", line=dict(color="#378ADD", width=1.5),
        hovertemplate="<b>%{x|%b %d}</b><br>Trend: %{y:,.0f} kWh<extra></extra>",
    ))
    fig_trend.update_layout(
        title="Trend component", height=220,
        margin=dict(t=40, b=40, l=50, r=10),
        xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with col_r:
    if "yearly" in forecast_df.columns:
        fig_seas = go.Figure()
        fig_seas.add_trace(go.Scatter(
            x=forecast_df["ds"], y=forecast_df["yearly"].round(3),
            mode="lines", line=dict(color="#1D9E75", width=1.5),
            hovertemplate="<b>%{x|%b %d}</b><br>Seasonal: %{y:.3f}<extra></extra>",
        ))
        fig_seas.update_layout(
            title="Yearly seasonality (multiplicative)", height=220,
            margin=dict(t=40, b=40, l=50, r=10),
            xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
            yaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
            showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
        )
        st.plotly_chart(fig_seas, use_container_width=True)

# ── Forecast table ────────────────────────────────────────────────────────────
with st.expander("View forecast table"):
    tbl = future_fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    tbl.columns = ["Date", "Forecast (kWh)", "Lower (90%)", "Upper (90%)"]
    tbl["Date"] = tbl["Date"].dt.strftime("%Y-%m-%d")
    for c in ["Forecast (kWh)", "Lower (90%)", "Upper (90%)"]:
        tbl[c] = tbl[c].clip(lower=0).round(0).astype(int)
    tbl["Est. cost"] = (tbl["Forecast (kWh)"] * rate).round(2).map("${:,.2f}".format)
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    st.download_button("Download forecast CSV", tbl.to_csv(index=False),
                       file_name="energy_forecast.csv", mime="text/csv")
