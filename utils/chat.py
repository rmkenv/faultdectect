"""
Ollama Cloud chat assistant for the fault detection app.

Connects to https://ollama.com API with Bearer auth.
Builds a context-aware system prompt from live pipeline results
so the model already knows the building's fault state before
the user types anything.

API key stored in Streamlit secrets (OLLAMA_API_KEY).
"""

import requests
import streamlit as st
from typing import Iterator


OLLAMA_API_URL = "https://ollama.com/api/chat"
DEFAULT_MODEL  = "gpt-oss:120b"
TIMEOUT        = 60


def _get_api_key() -> str | None:
    """Read OLLAMA_API_KEY from st.secrets or env, return None if missing."""
    try:
        return st.secrets["OLLAMA_API_KEY"]
    except Exception:
        import os
        return os.environ.get("OLLAMA_API_KEY")


def build_system_prompt(pipeline: dict | None) -> str:
    """
    Build a context-aware system prompt from the current pipeline results.
    If no pipeline data is loaded yet, returns a general FM assistant prompt.
    """
    base = (
        "You are an expert building energy analyst and facility management assistant. "
        "You have deep knowledge of HVAC systems, energy benchmarking, ASHRAE standards, "
        "CUSUM fault detection, degree-day normalization, and commercial building operations. "
        "Be concise and practical. When answering, prioritize actionable recommendations "
        "over general explanations. Use kWh, kBtu, and $/kWh units consistently. "
        "If you don't know something specific, say so rather than guessing."
    )

    if pipeline is None:
        return base + "\n\nNo building data is currently loaded."

    df             = pipeline["df"]
    faults         = pipeline["faults"]
    classifications = pipeline["classifications"]
    savings        = pipeline["savings"]
    res            = pipeline["res"]
    k              = pipeline["k"]
    rate           = pipeline["rate"]
    sqf            = pipeline["sqf"]
    label          = pipeline["building_label"]
    weather_source = pipeline.get("weather_source", "synthetic")

    n_days    = len(df)
    eui       = df["energy"].sum() * 3.412 / sqf
    avg_daily = df["energy"].mean()
    r2        = res["r_squared"]

    fault_lines = []
    for i, (f, cl) in enumerate(zip(faults, classifications)):
        start = df["date"].iloc[f["start"]].strftime("%b %d")
        end   = df["date"].iloc[f["end"]].strftime("%b %d")
        waste = sum(
            max(0, min((df.iloc[j].energy - df.iloc[j].predicted)
                       / max(df.iloc[j].predicted, 1), 0.6)) * df.iloc[j].energy
            for j in range(f["start"], f["end"] + 1)
        )
        fault_lines.append(
            f"  Fault {i+1}: {start}–{end} ({f['end']-f['start']+1} days), "
            f"type={cl.fault_type}, confidence={cl.confidence:.0%}, "
            f"peak CUSUM={f['peak']:.1f}σ, estimated waste=${waste*rate:,.0f}, "
            f"action='{cl.recommended_action}'"
        )

    fault_block = "\n".join(fault_lines) if fault_lines else "  None detected at current control limit."

    context = f"""

CURRENT BUILDING DATA
---------------------
Building: {label}
Analysis period: {df['date'].iloc[0].strftime('%b %d, %Y')} – {df['date'].iloc[-1].strftime('%b %d, %Y')} ({n_days} days)
Square footage: {sqf:,} sq ft
Electricity rate: ${rate}/kWh
Weather source: {weather_source}
Weather regression R²: {r2:.3f} ({'good fit' if r2 >= 0.5 else 'weak fit — temp data may be missing'})
Baseline EUI: {eui:.1f} kBtu/ft²/yr
Average daily consumption: {avg_daily:,.0f} kWh/day
CUSUM control limit (k): {k}

FAULT EVENTS ({len(faults)} detected)
{fault_block}

FINANCIAL SUMMARY
Waste to date: ${savings.waste_cost_to_date:,.0f}
Daily waste run rate: ${savings.daily_waste_cost:.2f}/day
Projected annual waste: ${savings.projected_annual_waste_cost:,.0f}
Savings if fixed today: ${savings.savings_if_fixed_cost:,.0f}

The user is looking at this data in a Streamlit dashboard. Answer questions about
this specific building's performance, fault events, recommended actions, and energy
management best practices. Reference the fault data above when relevant.
"""

    return base + context


def stream_chat(
    messages: list[dict],
    system_prompt: str,
    model: str = DEFAULT_MODEL,
) -> Iterator[str]:
    """
    Stream a chat response from Ollama Cloud API.
    Yields text chunks as they arrive.
    """
    api_key = _get_api_key()
    if not api_key:
        yield "⚠️ No OLLAMA_API_KEY found. Add it to your Streamlit secrets or environment."
        return

    payload = {
        "model": model,
        "stream": True,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        with requests.post(
            OLLAMA_API_URL,
            json=payload,
            headers=headers,
            stream=True,
            timeout=TIMEOUT,
        ) as resp:
            if resp.status_code == 401:
                yield "⚠️ Invalid API key. Check your OLLAMA_API_KEY in Streamlit secrets."
                return
            if resp.status_code != 200:
                yield f"⚠️ Ollama API error {resp.status_code}: {resp.text[:200]}"
                return

            import json
            for line in resp.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue

    except requests.exceptions.Timeout:
        yield "\n\n⚠️ Request timed out. Try a shorter question or check your connection."
    except requests.exceptions.ConnectionError:
        yield "\n\n⚠️ Could not reach Ollama API. Check your internet connection."
    except Exception as e:
        yield f"\n\n⚠️ Unexpected error: {e}"


def render_chat_panel(pipeline: dict | None) -> None:
    """
    Render a persistent chat assistant panel in the Streamlit sidebar.
    Maintains conversation history in st.session_state.
    Call this from render_sidebar() in shared.py.
    """
    st.divider()
    st.markdown("**⚡ Energy assistant**")

    api_key = _get_api_key()
    if not api_key:
        st.caption("Add `OLLAMA_API_KEY` to your Streamlit secrets to enable the assistant.")
        with st.expander("How to set up"):
            st.markdown("""
1. Get an API key at [ollama.com/settings/keys](https://ollama.com/settings/keys)
2. In Streamlit Cloud: **App settings → Secrets** and add:
```toml
OLLAMA_API_KEY = "your_key_here"
```
3. Locally: create `.streamlit/secrets.toml` with the same content
""")
        return

    # Model selector
    model = st.selectbox(
        "Model",
        ["gpt-oss:120b", "gpt-oss:8b", "llama3.3:70b", "mistral:7b"],
        index=0,
        key="chat_model",
        label_visibility="collapsed",
    )

    # Chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Display history
    chat_container = st.container(height=320)
    with chat_container:
        for msg in st.session_state.chat_messages:
            role_label = "**You:**" if msg["role"] == "user" else "**Assistant:**"
            st.markdown(f"{role_label} {msg['content']}")

    # Suggested starter questions when no history
    if not st.session_state.chat_messages:
        st.caption("Try asking:")
        starters = [
            "What's causing the biggest fault?",
            "What should I check first?",
            "Is my EUI good for this building type?",
            "What's the fastest payback fix?",
        ]
        for q in starters:
            if st.button(q, key=f"starter_{q}", use_container_width=False):
                st.session_state.chat_messages.append({"role": "user", "content": q})
                st.rerun()

    # Input
    user_input = st.chat_input("Ask about your building…", key="chat_input")

    if user_input:
        st.session_state.chat_messages.append({"role": "user", "content": user_input})

        system_prompt = build_system_prompt(pipeline)
        response_text = ""

        with chat_container:
            st.markdown("**You:** " + user_input)
            with st.spinner("Thinking…"):
                placeholder = st.empty()
                for chunk in stream_chat(
                    st.session_state.chat_messages[:-1] + [{"role": "user", "content": user_input}],
                    system_prompt,
                    model=model,
                ):
                    response_text += chunk
                    placeholder.markdown("**Assistant:** " + response_text + "▌")
                placeholder.markdown("**Assistant:** " + response_text)

        st.session_state.chat_messages.append({"role": "assistant", "content": response_text})

    # Clear button
    if st.session_state.chat_messages:
        if st.button("Clear chat", key="clear_chat", use_container_width=False):
            st.session_state.chat_messages = []
            st.rerun()
