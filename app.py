import streamlit as st
import numpy as np
import plotly.graph_objects as go
from shared import render_sidebar, load_pipeline

st.set_page_config(page_title="Fault Detection · CUSUM", page_icon="⚡", layout="wide")

st.markdown("<style>.block-container{padding-top:2rem}</style>", unsafe_allow_html=True)

cfg = render_sidebar()

st.title("Building energy fault detection")
st.caption("CUSUM statistical process control · weather-normalized interval meter data")

r = load_pipeline(cfg)
if r is None:
    st.info("Upload a CSV or switch to demo buildings to begin.")
    st.stop()

df, faults, fault_days, k = r["df"], r["faults"], r["fault_days"], r["k"]
res, rate, sqf = r["res"], r["rate"], r["sqf"]

# ── KPIs ──────────────────────────────────────────────────────────────────────
total_waste = sum(
    max(0, min((df.iloc[i].energy - df.iloc[i].predicted) / max(df.iloc[i].predicted, 1), 0.6))
    * df.iloc[i].energy
    for f in faults for i in range(f["start"], f["end"] + 1)
)
eui = df["energy"].sum() * 3.412 / sqf

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Days analyzed",  f"{len(df):,}")
c2.metric("Fault events",   len(faults))
c3.metric("Waste (kWh)",    f"{total_waste:,.0f}")
c4.metric("Waste cost",     f"${total_waste * rate:,.0f}")
c5.metric("Baseline EUI",   f"{eui:.1f} kBtu/ft²")

if cfg["data_mode"] == "Upload CSV":
    r2 = res["r_squared"]
    st.caption(f"Regression R² = **{r2:.3f}** " +
               ("— good fit ✓" if r2 >= 0.5 else "— weak fit; add a temp_f column for better results."))

st.divider()

# ── Charts ────────────────────────────────────────────────────────────────────
cl, cr = st.columns([2, 1])

with cl:
    st.subheader("CUSUM control chart")
    fig = go.Figure()
    for f in faults:
        fig.add_vrect(
            x0=df["date"].iloc[f["start"]], x1=df["date"].iloc[f["end"]],
            fillcolor="rgba(226,75,74,0.10)", line_width=0,
            annotation_text="fault", annotation_position="top left",
            annotation_font_size=10, annotation_font_color="#A32D2D",
        )
    fig.add_hline(y=k, line_dash="dash", line_color="#888780", line_width=1.2,
                  annotation_text=f"k={k}", annotation_position="right", annotation_font_size=11)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["cusum"].round(2), mode="lines",
        line=dict(color="#378ADD", width=1.5),
        hovertemplate="<b>%{x|%b %d}</b><br>CUSUM: %{y:.2f}σ<extra></extra>",
    ))
    fig.update_layout(height=280, margin=dict(t=10, b=40, l=50, r=20),
                      xaxis=dict(showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
                      yaxis=dict(title="CUSUM score (σ)", showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
                      showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12))
    st.plotly_chart(fig, use_container_width=True)

with cr:
    st.subheader("EUI vs degree days")
    norm_df  = df[~df["is_fault"]]
    fault_df = df[df["is_fault"]]
    dd_range = np.linspace(0, df["dd"].max() * 1.05, 100)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=norm_df["dd"], y=norm_df["energy"].round(0), mode="markers",
                              name="Normal", marker=dict(color="rgba(55,138,221,0.5)", size=5),
                              hovertemplate="DD:%{x:.0f} kWh:%{y:.0f}<extra>Normal</extra>"))
    fig2.add_trace(go.Scatter(x=fault_df["dd"], y=fault_df["energy"].round(0), mode="markers",
                              name="Fault", marker=dict(color="rgba(226,75,74,0.7)", size=6, symbol="triangle-up"),
                              hovertemplate="DD:%{x:.0f} kWh:%{y:.0f}<extra>Fault</extra>"))
    fig2.add_trace(go.Scatter(x=dd_range, y=np.round(res["intercept"] + res["slope"] * dd_range, 0),
                              mode="lines", name="Baseline", line=dict(color="#639922", width=1.5, dash="dot")))
    fig2.update_layout(height=280, margin=dict(t=10, b=40, l=50, r=10),
                       xaxis=dict(title="Degree days", showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
                       yaxis=dict(title="Daily energy (kWh)", showgrid=True, gridcolor="rgba(136,135,128,0.15)"),
                       legend=dict(font=dict(size=11), orientation="h", yanchor="bottom", y=1.02, x=0),
                       plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12))
    st.plotly_chart(fig2, use_container_width=True)

# ── Fault table ───────────────────────────────────────────────────────────────
st.subheader("Detected fault events")

if not faults:
    st.info("No faults detected. Try lowering k in the sidebar.")
else:
    rows = []
    for idx, (f, cl_obj) in enumerate(zip(faults, r["classifications"])):
        waste = sum(
            max(0, min((df.iloc[i].energy - df.iloc[i].predicted) / max(df.iloc[i].predicted, 1), 0.6))
            * df.iloc[i].energy for i in range(f["start"], f["end"] + 1)
        )
        peak = f["peak"]
        sev  = "High" if peak > k * 2.5 else "Medium" if peak > k * 1.5 else "Low"
        rows.append({
            "Event":           idx + 1,
            "Start date":      df["date"].iloc[f["start"]].strftime("%b %d, %Y"),
            "Duration (days)": f["end"] - f["start"] + 1,
            "Peak CUSUM (σ)":  round(peak, 1),
            "Likely type":     cl_obj.fault_type,
            "Confidence":      f"{cl_obj.confidence:.0%}",
            "Waste (kWh)":     round(waste),
            "Est. cost":       f"${round(waste * rate):,}",
            "Severity":        sev,
        })

    import pandas as pd
    ft = pd.DataFrame(rows)

    def sev_style(v):
        return {"High": "background-color:#FCEBEB;color:#791F1F",
                "Medium": "background-color:#FAEEDA;color:#633806",
                "Low": "background-color:#EAF3DE;color:#3B6D11"}.get(v, "")

    st.dataframe(ft.style.applymap(sev_style, subset=["Severity"]),
                 use_container_width=True, hide_index=True)
    st.download_button("Download fault report (CSV)", ft.to_csv(index=False),
                       file_name=f"fault_report_{r['building_label'].replace(' ','_')}.csv", mime="text/csv")
