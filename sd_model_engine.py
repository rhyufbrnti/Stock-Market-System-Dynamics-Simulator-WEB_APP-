"""
sd_model_engine.py

Modularized System Dynamics engine for stock-market simulation (Version: B - ready for web backend)

Features added / changed:
- modular functions (engine + plotting separated)
- parameter validation and merging
- supports multiple shocks (list of shock dicts)
- non-blocking plotting functions (return matplotlib figures)
- helpers to run simulation from CSV file
- functions return DataFrame (so backend can serialize to JSON)

Usage (from a web backend like Streamlit/Flask):

from sd_model_engine import run_simulation_from_csv, simulate_market_cap, plot_price_sentiment_marketcap

df = simulate_market_cap(P0=100.0, shares=1_000_000, F=95.0, S0=60.0, T=60, params=None, shocks=None)
fig = plot_price_sentiment_marketcap(df)
# then in Streamlit: st.pyplot(fig)

"""

from __future__ import annotations
import math
from typing import List, Dict, Optional, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_PARAMS = {
    "D0": 1.0,
    "a1": 0.05,
    "a2": 0.01,

    "S0_base": 1.0,
    "b1": 0.02,
    "b2": 0.03,

    "k": 0.1,
    "c": 0.01,

    "d1": 0.5,
    "d2": 0.3,
    "d3": 0.005,
    "d4": 0.05,
    "S_normal": 50.0
}


class SimulationInputError(ValueError):
    """Raised when input validation fails."""


def validate_inputs(
    P0: float,
    shares: float,
    F: Optional[float],
    S0: float,
    T: int,
    params: Optional[dict],
    shocks: Optional[List[dict]],
) -> dict:
    """Validate and normalize inputs. Returns merged params.

    Raises SimulationInputError on invalid inputs.
    """
    if not (isinstance(P0, (int, float)) and P0 > 0):
        raise SimulationInputError("P0 (initial price) must be a positive number")
    if not (isinstance(shares, (int, float)) and shares > 0):
        raise SimulationInputError("shares must be a positive number")
    if F is not None and not (isinstance(F, (int, float)) and F > 0):
        raise SimulationInputError("F (fundamental) must be a positive number or None")
    if not (isinstance(S0, (int, float)) and 0.0 <= S0 <= 100.0):
        raise SimulationInputError("S0 (sentiment) must be between 0 and 100")
    if not (isinstance(T, int) and T >= 1):
        raise SimulationInputError("T (time steps) must be an integer >= 1")

    # merge params
    merged = DEFAULT_PARAMS.copy()
    if params:
        if not isinstance(params, dict):
            raise SimulationInputError("params must be a dict if provided")
        merged.update(params)

    # validate shocks: allow None or list of dicts with keys t_shock, delta_sentiment, delta_fundamental
    if shocks is not None:
        if not isinstance(shocks, list):
            raise SimulationInputError("shocks must be a list of shock dicts or None")
        for s in shocks:
            if not isinstance(s, dict):
                raise SimulationInputError("each shock must be a dict")
            if "t_shock" not in s:
                raise SimulationInputError("shock dict must include 't_shock'")
            if not isinstance(s["t_shock"], int) or s["t_shock"] < 0:
                raise SimulationInputError("'t_shock' must be int >= 0")
            # optional fields
            if "delta_sentiment" in s and not isinstance(s["delta_sentiment"], (int, float)):
                raise SimulationInputError("delta_sentiment must be numeric")
            if "delta_fundamental" in s and not isinstance(s["delta_fundamental"], (int, float)):
                raise SimulationInputError("delta_fundamental must be numeric (fraction, e.g. -0.2)")

    return merged


def _apply_shocks_to_state(shocks: Optional[List[dict]], t: int, sentiment_array: np.ndarray, fundamental_array: np.ndarray):
    """Apply all shocks scheduled at time t to the current state arrays in-place."""
    if not shocks:
        return
    for s in shocks:
        if s.get("t_shock") == t:
            ds = s.get("delta_sentiment", 0.0)
            sentiment_array[t] = np.clip(sentiment_array[t] + ds, 0.0, 100.0)
            if "delta_fundamental" in s and s["delta_fundamental"] is not None:
                # delta_fundamental expressed as fraction, e.g. -0.15
                fundamental_array[t] = fundamental_array[t] * (1.0 + float(s["delta_fundamental"]))


def simulate_market_cap(
    P0: float,
    shares: float,
    F: Optional[float] = None,
    S0: float = 50.0,
    T: int = 60,
    params: Optional[dict] = None,
    shocks: Optional[List[dict]] = None,
    add_noise: bool = False,
    noise_scale: float = 0.0,
) -> pd.DataFrame:
    """Simulate market dynamics and return results as pandas.DataFrame.

    Parameters
    ----------
    P0, shares, F, S0, T as before.
    params : dict or None
        Overrides default model parameters.
    shocks : list of dict
        Each dict: {"t_shock": int, "delta_sentiment": float (optional), "delta_fundamental": float (optional)}
    add_noise : bool
        If True, add Gaussian noise to delta_price each step (small random component)
    noise_scale : float
        Standard deviation for noise relative to P0 (e.g. 0.01)

    Returns
    -------
    df : pandas.DataFrame
        Columns: t, Price, Sentiment, Fundamental, MarketCap, Demand, Supply, Mispricing, DeltaPrice
    """
    merged_params = validate_inputs(P0, shares, F, S0, T, params, shocks)

    if F is None:
        F = P0

    t_range = np.arange(T + 1)

    price = np.zeros(T + 1)
    sentiment = np.zeros(T + 1)
    fundamental = np.zeros(T + 1)
    market_cap = np.zeros(T + 1)
    demand = np.zeros(T + 1)
    supply = np.zeros(T + 1)
    mispricing = np.zeros(T + 1)
    delta_price = np.zeros(T + 1)

    price[0] = float(P0)
    sentiment[0] = float(S0)
    fundamental[0] = float(F)
    market_cap[0] = price[0] * shares
    mispricing[0] = price[0] - fundamental[0]

    for t in range(T):
        # apply shocks scheduled at time t
        _apply_shocks_to_state(shocks, t, sentiment, fundamental)

        mispricing[t] = price[t] - fundamental[t]

        # demand & supply
        demand[t] = (
            merged_params["D0"]
            + merged_params["a1"] * (sentiment[t] / 100.0)
            - merged_params["a2"] * mispricing[t]
        )

        supply[t] = (
            merged_params["S0_base"]
            + merged_params["b1"] * max(mispricing[t], 0.0)
            - merged_params["b2"] * (sentiment[t] / 100.0)
        )

        # price change
        dp = (
            merged_params["k"] * (demand[t] - supply[t])
            - merged_params["c"] * mispricing[t]
        )

        # optional noise
        if add_noise and noise_scale > 0.0:
            dp += np.random.normal(loc=0.0, scale=noise_scale * P0)

        price[t + 1] = max(price[t] + dp, 0.01)
        delta_price[t + 1] = price[t + 1] - price[t]

        # sentiment update
        if t == 0:
            last_delta = 0.0
        else:
            last_delta = price[t] - price[t - 1]

        sentiment[t + 1] = (
            sentiment[t]
            + merged_params["d1"] * last_delta
            - merged_params["d2"] * abs(last_delta)
            - merged_params["d3"] * mispricing[t]
            + merged_params["d4"] * (merged_params["S_normal"] - sentiment[t])
        )

        sentiment[t + 1] = np.clip(sentiment[t + 1], 0.0, 100.0)

        # fundamental carries forward unless shocked (we already applied shocks above)
        fundamental[t + 1] = fundamental[t]

        market_cap[t + 1] = price[t + 1] * shares

    # fill last timestep diagnostics
    mispricing[-1] = price[-1] - fundamental[-1]
    demand[-1] = demand[-2]
    supply[-1] = supply[-2]

    df = pd.DataFrame({
        "t": t_range,
        "Price": price,
        "DeltaPrice": delta_price,
        "Sentiment": sentiment,
        "Fundamental": fundamental,
        "MarketCap": market_cap,
        "Demand": demand,
        "Supply": supply,
        "Mispricing": mispricing,
    })

    return df


# -------------------------
# Plotting helpers (return matplotlib.Figure)
# -------------------------

def plot_price_sentiment_marketcap(df: pd.DataFrame, title_prefix: str = "Simulation") -> plt.Figure:
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(df["t"], df["Price"], label="Price")
    axes[0].plot(df["t"], df["Fundamental"], linestyle="--", label="Fundamental (F)")
    axes[0].set_ylabel("Price")
    axes[0].set_title(f"{title_prefix} - Stock Price")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(df["t"], df["Sentiment"], label="Sentiment")
    axes[1].set_ylabel("Sentiment (0-100)")
    axes[1].set_title(f"{title_prefix} - Investor Sentiment")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(df["t"], df["MarketCap"], label="MarketCap")
    axes[2].set_ylabel("MarketCap")
    axes[2].set_xlabel("Time step")
    axes[2].set_title(f"{title_prefix} - Market Capitalization")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    return fig


def plot_demand_supply_mispricing(df: pd.DataFrame, title_prefix: str = "Simulation") -> plt.Figure:
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax[0].plot(df["t"], df["Demand"], label="Demand")
    ax[0].plot(df["t"], df["Supply"], label="Supply")
    ax[0].set_ylabel("Volume")
    ax[0].set_title(f"{title_prefix} - Demand vs Supply")
    ax[0].legend()
    ax[0].grid(True)

    ax[1].plot(df["t"], df["Mispricing"], label="Mispricing (Price - Fundamental)")
    ax[1].axhline(0, linestyle="--", color="gray", linewidth=0.8)
    ax[1].set_ylabel("Mispricing")
    ax[1].set_xlabel("Time step")
    ax[1].set_title(f"{title_prefix} - Mispricing")
    ax[1].legend()
    ax[1].grid(True)

    plt.tight_layout()
    return fig


# -------------------------
# Helpers to integrate with CSV / existing dataset
# -------------------------

def run_simulation_from_csv(
    dataset_path: str,
    company_code: str,
    T: int = 60,
    params: Optional[dict] = None,
    shocks: Optional[List[dict]] = None,
    add_noise: bool = False,
    noise_scale: float = 0.0,
) -> pd.DataFrame:
    """Read dataset (expects columns Code, LastPrice, Shares) and run simulation.

    Returns DataFrame from simulate_market_cap.
    """
    df = pd.read_csv(dataset_path)
    if "Code" not in df.columns or "LastPrice" not in df.columns or "Shares" not in df.columns:
        raise SimulationInputError("dataset must contain columns: Code, LastPrice, Shares")

    selected = df[df["Code"] == company_code]
    if selected.empty:
        raise SimulationInputError(f"company code '{company_code}' not found in dataset")

    P0 = float(selected.iloc[0]["LastPrice"])
    shares = float(selected.iloc[0]["Shares"])
    F = P0 * 0.95
    S0 = 50.0

    return simulate_market_cap(P0=P0, shares=shares, F=F, S0=S0, T=T, params=params, shocks=shocks, add_noise=add_noise, noise_scale=noise_scale)


# -------------------------
# Quick CLI-style example (not run automatically)
# -------------------------
if __name__ == "__main__":
    # small demo using the same dataset path from the project - you can change this path
    dataset_path = r"C:\Users\Rahayu Febrianti\Downloads\UTS_Model\dataset.csv"
    try:
        df_demo = run_simulation_from_csv(dataset_path, "PRAY", T=60, shocks=[{"t_shock": 20, "delta_sentiment": -25.0, "delta_fundamental": -0.15}])
        print(df_demo.head())
        print(df_demo.tail())
        fig1 = plot_price_sentiment_marketcap(df_demo, title_prefix="Demo PRAY")
        fig2 = plot_demand_supply_mispricing(df_demo, title_prefix="Demo PRAY")
        fig1.show()
        fig2.show()
    except Exception as e:
        print("Demo run failed:", e)
