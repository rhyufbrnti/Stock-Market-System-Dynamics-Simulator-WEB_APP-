import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sd_model_engine import (
    simulate_market_cap,
    run_simulation_from_csv,
    plot_price_sentiment_marketcap,
    plot_demand_supply_mispricing,
)

# ------------------
# UI THEME + CSS
# ------------------
st.set_page_config(page_title="Stock Market SD Simulator", layout="wide")

st.markdown(
    """
  <style>

/* ======================================================
   GLOBAL COLORS (Theme A)
   ====================================================== */
:root {
    --navy: #1F2A44;
    --white: #ffffff;
    --yellow: #f1c40f;
    --text-main: #1a2b48;
    --bg-main: #f2f4f7;
}

/* ======================================================
   MAIN AREA (soft light)
   ====================================================== */
.stApp {
    background-color: var(--bg-main) !important;
    color: var(--text-main) !important;
}

/* ======================================================
   SIDEBAR (full navy elegant)
   ====================================================== */
section[data-testid="stSidebar"] {
    background-color: var(--navy) !important;
    color: var(--white) !important;
}

section[data-testid="stSidebar"] * {
    color: var(--white) !important;
}

/* ======================================================
   TOP BAR / HEADER (match navy)
   ====================================================== */
header[data-testid="stHeader"],
header[data-testid="stHeader"] .css-18ni7ap {
    background-color: var(--navy) !important;
}

header[data-testid="stHeader"] * {
    color: var(--white) !important;
}

/* ======================================================
   INPUT FIELDS (clean white)
   ====================================================== */
input[type="number"],
input[type="text"],
input[type="email"],
input[type="password"],
textarea,
select {
    background-color: var(--white) !important;
    color: var(--text-main) !important;
    border: 1px solid #cbd3dd !important;
    border-radius: 6px !important;
}

input:focus,
textarea:focus,
select:focus {
    border-color: var(--yellow) !important;
    box-shadow: 0 0 0 2px #f1c40f55 !important;
}

/* ======================================================
   BUTTONS (yellow brand)
   ====================================================== */
.stButton > button,
.stDownloadButton > button,
button[kind="primary"],
button[kind="secondary"] {
    background-color: var(--yellow) !important;
    color: #000 !important;
    font-weight: 700 !important;
    border-radius: 8px !important;
    border: none !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #d4ac0d !important;
    color: #fff !important;
}

.stButton > button:active,
.stDownloadButton > button:active {
    background-color: var(--white) !important;
    color: var(--navy) !important;
    border: 1px solid #d4ac0d !important;
}

/* ======================================================
   SLIDER (yellow brand)
   ====================================================== */
.stSlider > div > div > div > div {
    background-color: var(--yellow) !important;
}

.stSlider > div > div > div {
    background-color: #d4ac0d33 !important;
}

/* ======================================================
   CHECKBOX (yellow checkmark)
   ====================================================== */
.stCheckbox svg {
    stroke: var(--yellow) !important;
    fill: var(--yellow) !important;
}

/* ======================================================
   ICONS — FIX MATERIAL ICON ALWAYS WHITE IN SIDEBAR
   ====================================================== */
section[data-testid="stSidebar"] span[data-testid="stIconMaterial"] {
    color: var(--white) !important;
    fill: var(--white) !important;
    opacity: 1 !important;
}

/* Collapse/Expand Sidebar Buttons */
button[title="Collapse sidebar"] span[data-testid="stIconMaterial"],
button[title="Expand sidebar"] span[data-testid="stIconMaterial"] {
    color: var(--white) !important;
    fill: var(--white) !important;
    opacity: 1 !important;
}

button[title="Collapse sidebar"],
button[title="Expand sidebar"] {
    opacity: 1 !important;
}

/* ======================================================
   MAIN AREA ICONS (dark navy)
   ====================================================== */
.stApp span[data-testid="stIconMaterial"] {
    color: var(--text-main) !important;
    fill: var(--text-main) !important;
}

</style>

    """,
    unsafe_allow_html=True,
)

# ------------------
# Helper: pretty format
# ------------------

def fmt_large(x):
    try:
        if abs(x) >= 1e12:
            return f"{x/1e12:.2f}T"
        if abs(x) >= 1e9:
            return f"{x/1e9:.2f}B"
        if abs(x) >= 1e6:
            return f"{x/1e6:.2f}M"
        return f"{x:,.2f}"
    except Exception:
        return str(x)

# ------------------
# Sidebar inputs
# ------------------
st.sidebar.markdown(
    "<div style='margin-top: -10px; margin-bottom: 15px; font-size: 26px; font-weight: 700;'>⚙️ Simulation Controls</div>",
    unsafe_allow_html=True
)

use_csv = st.sidebar.checkbox("Load initial values from dataset.csv", value=True)



# dataset path (local project) — user dataset should be placed in project root
DATASET_PATH = "dataset.csv"

# common inputs
T = st.sidebar.number_input("Time Steps (T)", min_value=10, max_value=720, value=60)
add_noise = st.sidebar.checkbox("Add stochastic noise", value=False)
noise_scale = 0.0
if add_noise:
    noise_scale = st.sidebar.slider("Noise scale (std dev relative to P0)", 0.0, 0.1, 0.01, step=0.005)

# shock builder
st.sidebar.markdown("---")
st.sidebar.markdown("### Shock configuration (optional)")
add_shock = st.sidebar.checkbox("Enable shock", value=False)
shocks = []
if add_shock:
    t_shock = st.sidebar.number_input("Shock time (t_shock)", min_value=0, max_value=int(T), value=20)
    delta_sent = st.sidebar.number_input("Delta Sentiment (points)", value=-25.0)
    delta_fund = st.sidebar.number_input("Delta Fundamental (fraction, e.g. -0.15)", value=-0.15)
    shocks.append({"t_shock": int(t_shock), "delta_sentiment": float(delta_sent), "delta_fundamental": float(delta_fund)})

st.sidebar.markdown("---")
st.sidebar.markdown("© UTS Model — SD Simulator")

# ------------------
# Main layout: Header
# ------------------

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("<h1>📈 Stock Market System Dynamics Simulator</h1>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Interactive dashboard to explore how sentiment, mispricing, and shocks drive price & market cap dynamics. Built from a stock-flow SD model.</p>", unsafe_allow_html=True)
with col2:
    st.image("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAABhklEQVR4nO3avU4CURjG8Q9YgkE0iJwQmR2R6gq6gkFqS0sL6B4QvQ0XQyqgkhhJYp1JpVi2hGk2QpIk1QnwF7c6J2e+8c9Oe7+7v7v7v7j6XfQxAswBmwBmwBmwBmwBmwBmwBmwBmwBmwJ+1wz9pQFQ2jv4d6kYJg5y3T2gq0b3m8yq0d3n8yq0f3n8yo8f3o4w7G+E0wBkwBkwBkwBkwBkwBkwBkwBkwBkwB8q2DOY9Zt3aHeK5i3dZ1n1g1n0g1n0g1n1g1n1g1n1g9J/9wq7V0YwBkwBkwBkwBkwBkwBkwBkwBkywz8b46dN0oJgvQ9n1g1n0g1n0g1m0g1m0g1m0g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g1m8g6O3+vQ1l3k3gAAAABJRU5ErkJggg==", width=80)

st.markdown("---")

# ------------------
# Input mode: CSV or Manual
# ------------------

if use_csv:
    st.markdown("### Input: dataset.csv (local)")
    company_code = st.text_input("Company Code", value="PRAY")
    run_button = st.button("▶ Run Simulation from CSV")
    if run_button:
        try:
            with st.spinner("Running simulation from CSV..."):
                df = run_simulation_from_csv(DATASET_PATH, company_code, T=int(T), shocks=shocks if shocks else None, add_noise=add_noise, noise_scale=noise_scale)
            st.success(f"Simulation completed for {company_code}")

            # show results
            # Summary KPIs
            final = df.iloc[-1]
            initial = df.iloc[0]
            max_mis = df['Mispricing'].abs().max()

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown("<div class='card'><div class='muted'>Initial Price</div><div class='kpi'>" + fmt_large(initial['Price']) + "</div></div>", unsafe_allow_html=True)
            k2.markdown("<div class='card'><div class='muted'>Final Price</div><div class='kpi'>" + fmt_large(final['Price']) + "</div></div>", unsafe_allow_html=True)
            k3.markdown("<div class='card'><div class='muted'>Final Market Cap</div><div class='kpi'>" + fmt_large(final['MarketCap']) + "</div></div>", unsafe_allow_html=True)
            k4.markdown("<div class='card'><div class='muted'>Max |Mispricing|</div><div class='kpi'>" + fmt_large(max_mis) + "</div></div>", unsafe_allow_html=True)

            # Tabs for graphs
            tabs = st.tabs(["Price Dynamics", "Sentiment", "Market Cap", "Demand vs Supply", "Mispricing"])
            with tabs[0]:
                fig = plot_price_sentiment_marketcap(df, title_prefix=f"{company_code} - Price")
                st.pyplot(fig)
            with tabs[1]:
                st.line_chart(df.set_index('t')['Sentiment'])
            with tabs[2]:
                st.line_chart(df.set_index('t')['MarketCap'])
            with tabs[3]:
                fig2 = plot_demand_supply_mispricing(df, title_prefix=f"{company_code} - Demand/Supply")
                st.pyplot(fig2)
            with tabs[4]:
                st.line_chart(df.set_index('t')['Mispricing'])

            # Download CSV
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(label="Download results (CSV)", data=csv, file_name=f"simulation_{company_code}.csv", mime='text/csv')

        except Exception as e:
            st.error(f"Simulation failed: {e}")

else:
    st.markdown("### Input: Manual parameters")
    P0 = st.number_input("Initial Price (P0)", value=100.0, step=0.1)
    shares = st.number_input("Shares", value=1_000_000, step=1)
    F = st.number_input("Fundamental Value (F)", value=95.0, step=0.1)
    S0 = st.slider("Initial Sentiment (S0)", 0, 100, 60)

    run_button2 = st.button("▶ Run Custom Simulation")
    if run_button2:
        try:
            with st.spinner("Running custom simulation..."):
                df = simulate_market_cap(P0=float(P0), shares=float(shares), F=float(F), S0=float(S0), T=int(T), shocks=shocks if shocks else None, add_noise=add_noise, noise_scale=noise_scale)
            st.success("Custom simulation completed.")

            final = df.iloc[-1]
            initial = df.iloc[0]
            max_mis = df['Mispricing'].abs().max()

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown("<div class='card'><div class='muted'>Initial Price</div><div class='kpi'>" + fmt_large(initial['Price']) + "</div></div>", unsafe_allow_html=True)
            k2.markdown("<div class='card'><div class='muted'>Final Price</div><div class='kpi'>" + fmt_large(final['Price']) + "</div></div>", unsafe_allow_html=True)
            k3.markdown("<div class='card'><div class='muted'>Final Market Cap</div><div class='kpi'>" + fmt_large(final['MarketCap']) + "</div></div>", unsafe_allow_html=True)
            k4.markdown("<div class='card'><div class='muted'>Max |Mispricing|</div><div class='kpi'>" + fmt_large(max_mis) + "</div></div>", unsafe_allow_html=True)

            tabs = st.tabs(["Price Dynamics", "Sentiment", "Market Cap", "Demand vs Supply", "Mispricing"])
            with tabs[0]:
                fig = plot_price_sentiment_marketcap(df, title_prefix="Custom - Price")
                st.pyplot(fig)
            with tabs[1]:
                st.line_chart(df.set_index('t')['Sentiment'])
            with tabs[2]:
                st.line_chart(df.set_index('t')['MarketCap'])
            with tabs[3]:
                fig2 = plot_demand_supply_mispricing(df, title_prefix="Custom - Demand/Supply")
                st.pyplot(fig2)
            with tabs[4]:
                st.line_chart(df.set_index('t')['Mispricing'])

            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(label="Download results (CSV)", data=csv, file_name=f"simulation_custom.csv", mime='text/csv')

        except Exception as e:
            st.error(f"Custom simulation failed: {e}")

# ------------------
# Scenario comparison (side-by-side)
# ------------------
st.markdown("---")
st.markdown("## 🔁 Compare Scenarios")
compare_mode = st.checkbox("Enable scenario comparison (run two scenarios)")
if compare_mode:
    with st.form(key='compare_form'):
        colA, colB = st.columns(2)
        with colA:
            st.subheader("Scenario A")
            sa_use_csv = st.checkbox("A: use CSV", key='a_csv')
            if sa_use_csv:
                sa_code = st.text_input("A: Company Code", value="PRAY", key='a_code')
            else:
                sa_P0 = st.number_input("A: P0", value=100.0, key='a_p0')
                sa_shares = st.number_input("A: Shares", value=1_000_000, key='a_shares')
        with colB:
            st.subheader("Scenario B")
            sb_use_csv = st.checkbox("B: use CSV", key='b_csv')
            if sb_use_csv:
                sb_code = st.text_input("B: Company Code", value="PRAY", key='b_code')
            else:
                sb_P0 = st.number_input("B: P0", value=100.0, key='b_p0')
                sb_shares = st.number_input("B: Shares", value=1_000_000, key='b_shares')

        submit_compare = st.form_submit_button("Run comparison")

    if submit_compare:
        try:
            with st.spinner("Running both scenarios..."):
                # scenario A
                if 'sa_use_csv' in locals() and sa_use_csv:
                    dfA = run_simulation_from_csv(DATASET_PATH, sa_code, T=int(T), shocks=shocks if shocks else None, add_noise=add_noise, noise_scale=noise_scale)
                else:
                    dfA = simulate_market_cap(P0=float(sa_P0), shares=float(sa_shares), F=None, S0=50.0, T=int(T), shocks=shocks if shocks else None, add_noise=add_noise, noise_scale=noise_scale)

                # scenario B
                if 'sb_use_csv' in locals() and sb_use_csv:
                    dfB = run_simulation_from_csv(DATASET_PATH, sb_code, T=int(T), shocks=shocks if shocks else None, add_noise=add_noise, noise_scale=noise_scale)
                else:
                    dfB = simulate_market_cap(P0=float(sb_P0), shares=float(sb_shares), F=None, S0=50.0, T=int(T), shocks=shocks if shocks else None, add_noise=add_noise, noise_scale=noise_scale)

            # side-by-side plots
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Scenario A - Price**")
                figA = plot_price_sentiment_marketcap(dfA, title_prefix="Scenario A")
                st.pyplot(figA)
            with c2:
                st.markdown("**Scenario B - Price**")
                figB = plot_price_sentiment_marketcap(dfB, title_prefix="Scenario B")
                st.pyplot(figB)

            # comparison KPIs
            colA_k, colB_k = st.columns(2)
            with colA_k:
                st.markdown("<div class='card'><div class='muted'>Scenario A - Final Price</div><div class='kpi'>" + fmt_large(dfA.iloc[-1]['Price']) + "</div></div>", unsafe_allow_html=True)
            with colB_k:
                st.markdown("<div class='card'><div class='muted'>Scenario B - Final Price</div><div class='kpi'>" + fmt_large(dfB.iloc[-1]['Price']) + "</div></div>", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Scenario comparison failed: {e}")

# ------------------
# Footer
# ------------------
st.markdown("---")
st.markdown("Built for UTS — System Dynamics stock market simulator. Developed with ❤️ and Python.")
