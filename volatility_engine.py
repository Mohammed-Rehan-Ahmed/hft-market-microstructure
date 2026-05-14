"""
volatility_engine.py
--------------------
Analyzes price volatility using rolling windows and Z-scores.

This module reads the 1-minute OHLCV bars produced by ohlcv_resampler.py
and computes volatility metrics used by professional traders and analysts.

Concepts covered:
    1. Rolling volatility     - how much prices are moving in a given window
    2. Z-score                - how unusual a price move is (in standard deviations)
    3. Realized volatility    - annualized volatility from recent returns
    4. Volatility regimes     - classifying market as calm / normal / volatile / extreme
    5. High-volatility events - automatically detecting anomalous windows

Why volatility matters:
    - Risk management: knowing how much a stock can move in a day
    - Trading signals: unusual moves often precede bigger moves
    - Spread behavior: bid-ask spread widens when volatility is high
"""

import numpy as np
import pandas as pd


# ============================================================
# SECTION 1: ROLLING VOLATILITY
# ============================================================

def compute_rolling_volatility(returns, window=20):
    """
    Compute rolling standard deviation of returns.

    What this measures:
        Over the last `window` bars, how much did returns vary?
        High std = prices jumping around = volatile market
        Low std  = prices stable = calm market

    Parameters
    ----------
    returns : pd.Series of log returns (from ohlcv_resampler)
    window  : number of bars to look back (default 20 = ~20 minutes)

    Returns
    -------
    pd.Series of rolling volatility values

    Note on ddof=1:
        We use ddof=1 (sample std, not population std) because we are
        estimating volatility from a sample, not the full population.
        This is standard practice in statistics and finance.
    """
    return returns.rolling(window=window, min_periods=2).std()


def compute_ewm_volatility(returns, span=20):
    """
    Compute Exponentially Weighted Moving volatility.

    Unlike rolling std which weights all past observations equally,
    EWM gives MORE weight to recent observations.

    Example:
        If span=20, the most recent return gets ~10% weight,
        the one before ~9%, and so on (decaying exponentially).

    This makes EWM volatility react FASTER to sudden market moves,
    which is why it's preferred in real trading systems.

    Parameters
    ----------
    returns : pd.Series of log returns
    span    : controls decay speed (higher = slower to react)
    """
    return returns.ewm(span=span, adjust=False).std()


def compute_realized_volatility(returns, window=20, trading_periods=375):
    """
    Compute annualized realized volatility.

    Formula:
        RV = std(returns) * sqrt(trading_periods) * sqrt(252)

    Why annualize?
        Volatility of 0.002 per minute sounds small.
        Annualized to ~30% per year, that's very meaningful.
        Annualizing makes it comparable across different assets and timeframes.

    Parameters
    ----------
    returns         : pd.Series of log returns
    window          : lookback window in bars
    trading_periods : bars per trading day (375 for 1-min bars in NSE session)
    """
    rolling_std = returns.rolling(window=window, min_periods=2).std()

    # Annualize: multiply by sqrt(bars per day) * sqrt(trading days per year)
    annualization_factor = np.sqrt(trading_periods * 252)
    return rolling_std * annualization_factor


# ============================================================
# SECTION 2: Z-SCORE COMPUTATION
# ============================================================

def compute_zscore(series, window=20):
    """
    Compute rolling Z-score of a time series.

    Formula:
        Z = (current_value - rolling_mean) / rolling_std

    What Z-score tells you:
        Z =  0.0  -> current value is exactly at the average
        Z =  2.0  -> current value is 2 standard deviations ABOVE average
        Z = -2.0  -> current value is 2 standard deviations BELOW average
        Z >  3.0  -> rare event (only ~0.3% of normal data exceeds this)
        Z < -3.0  -> rare event in the other direction

    In trading:
        |Z| > 2.0 -> unusual move, worth investigating
        |Z| > 3.0 -> potential anomaly, spike, or news event

    Parameters
    ----------
    series : pd.Series (returns, spread, volume, etc.)
    window : lookback window for computing mean and std
    """
    rolling_mean = series.rolling(window=window, min_periods=2).mean()
    rolling_std  = series.rolling(window=window, min_periods=2).std()

    # Avoid division by zero: replace 0 std with NaN
    rolling_std = rolling_std.replace(0, np.nan)

    zscore = (series - rolling_mean) / rolling_std
    return zscore.round(4)


def compute_return_zscore(ohlcv_df, window=20):
    """Z-score applied to log returns -- detects abnormal price moves."""
    return compute_zscore(ohlcv_df["Log_Return"], window=window)


def compute_volume_zscore(ohlcv_df, window=20):
    """Z-score applied to volume -- detects abnormal trading activity."""
    return compute_zscore(ohlcv_df["Volume"], window=window)


def compute_spread_zscore(ohlcv_df, window=20):
    """Z-score applied to bid-ask spread -- detects market stress."""
    return compute_zscore(ohlcv_df["Avg_Spread"], window=window)


# ============================================================
# SECTION 3: VOLATILITY REGIME CLASSIFICATION
# ============================================================

def classify_volatility_regime(zscore_series):
    """
    Classify each bar into a volatility regime based on its Z-score.

    Regimes:
        CALM     : |Z| <= 1.0  -> normal quiet market
        NORMAL   : |Z| <= 2.0  -> slightly elevated activity
        VOLATILE : |Z| <= 3.0  -> high activity, caution needed
        EXTREME  : |Z| >  3.0  -> anomaly, possible news/event

    These thresholds come from the properties of the normal distribution:
        68% of data falls within 1 std  (CALM zone)
        95% of data falls within 2 std  (NORMAL zone)
        99.7% of data falls within 3 std (VOLATILE zone)
        0.3% of data exceeds 3 std      (EXTREME zone)

    Parameters
    ----------
    zscore_series : pd.Series of Z-scores

    Returns
    -------
    pd.Series of strings: 'CALM', 'NORMAL', 'VOLATILE', 'EXTREME'
    """
    abs_z = zscore_series.abs()

    conditions = [
        abs_z <= 1.0,
        abs_z <= 2.0,
        abs_z <= 3.0,
        abs_z >  3.0
    ]
    choices = ["CALM", "NORMAL", "VOLATILE", "EXTREME"]

    return pd.Series(
        np.select(conditions, choices, default="UNKNOWN"),
        index=zscore_series.index
    )


# ============================================================
# SECTION 4: HIGH-VOLATILITY EVENT DETECTION
# ============================================================

def detect_volatility_events(ohlcv_df, return_z_threshold=2.5, volume_z_threshold=1.0):
    """
    Detect high-volatility events based on abnormal price moves.

    At 1-minute bar resolution, volume spikes get averaged out due to
    aggregation bias, so we detect events using return Z-score only.
    Volume Z-score is kept as a parameter for reference but not used
    as a filter condition.
    """
    price_spike = ohlcv_df["Return_Zscore"].abs() >= return_z_threshold

    events = ohlcv_df[price_spike].copy()
    events["Event_Type"] = np.where(
        events["Log_Return"] > 0,
        "PRICE_SURGE",
        "PRICE_CRASH"
    )
    return events


def compute_spread_volatility_correlation(ohlcv_df, window=30):
    """
    Compute rolling correlation between spread and volatility.

    Key insight in market microstructure:
        When volatility goes up, market makers WIDEN the spread
        to protect themselves from informed traders.

    So we expect a POSITIVE correlation between spread and volatility.
    A high correlation (>0.5) confirms our synthetic data is realistic.

    Parameters
    ----------
    ohlcv_df : DataFrame with Rolling_Vol and Avg_Spread columns
    window   : lookback window for correlation (default 30 bars)
    """
    return ohlcv_df["Rolling_Vol"].rolling(window=window).corr(
        ohlcv_df["Avg_Spread"]
    ).round(4)


# ============================================================
# SECTION 5: SUMMARY STATISTICS
# ============================================================

def print_volatility_summary(ohlcv_df):
    """Print a clean summary of all volatility metrics."""

    print("\n" + "="*60)
    print("  VOLATILITY ENGINE SUMMARY")
    print("="*60)

    # --- Return stats ---
    returns = ohlcv_df["Log_Return"].dropna()
    print(f"\n  [Returns]")
    print(f"  Mean return per bar  : {returns.mean():.6f}")
    print(f"  Std of returns       : {returns.std():.6f}")
    print(f"  Min return (worst)   : {returns.min():.6f}")
    print(f"  Max return (best)    : {returns.max():.6f}")

    # --- Volatility stats ---
    rv = ohlcv_df["Realized_Vol"].dropna()
    print(f"\n  [Realized Volatility - Annualized]")
    print(f"  Mean                 : {rv.mean()*100:.2f}%")
    print(f"  Peak                 : {rv.max()*100:.2f}%")
    print(f"  Trough               : {rv.min()*100:.2f}%")

    # --- Z-score stats ---
    rz = ohlcv_df["Return_Zscore"].dropna()
    print(f"\n  [Return Z-scores]")
    print(f"  Mean Z-score         : {rz.mean():.4f}")
    print(f"  Max Z-score          : {rz.max():.4f}")
    print(f"  Min Z-score          : {rz.min():.4f}")
    print(f"  Bars with |Z| > 2    : {(rz.abs() > 2).sum()}")
    print(f"  Bars with |Z| > 3    : {(rz.abs() > 3).sum()}")

    # --- Regime distribution ---
    regime_counts = ohlcv_df["Vol_Regime"].value_counts()
    total = len(ohlcv_df.dropna(subset=["Vol_Regime"]))
    print(f"\n  [Volatility Regime Distribution]")
    for regime in ["CALM", "NORMAL", "VOLATILE", "EXTREME"]:
        count = regime_counts.get(regime, 0)
        pct   = count / total * 100 if total > 0 else 0
        bar   = "#" * int(pct / 2)
        print(f"  {regime:<10}: {count:>4} bars ({pct:5.1f}%)  {bar}")

    # --- Events ---
    events = ohlcv_df[ohlcv_df.get("Event_Type", pd.Series(dtype=str)).notna()]
    print(f"\n  [High-Volatility Events Detected]")

    event_col = "Event_Type"
    if event_col in ohlcv_df.columns:
        events = ohlcv_df[ohlcv_df[event_col].notna()]
        surges = (events[event_col] == "PRICE_SURGE").sum()
        crashes = (events[event_col] == "PRICE_CRASH").sum()
        print(f"  Total events         : {len(events)}")
        print(f"  Price surges         : {surges}")
        print(f"  Price crashes        : {crashes}")
    else:
        print("  Run detect_volatility_events() first.")

    print("="*60 + "\n")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ----------------------------------------------------------
    # STEP 1: Load OHLCV data from Phase 1
    # ----------------------------------------------------------
    print("Loading OHLCV data...")
    df = pd.read_csv(
        "data/ohlcv_1min.csv",
        index_col="timestamp",
        parse_dates=True
    )
    print(f"Loaded {len(df):,} bars\n")

    # ----------------------------------------------------------
    # STEP 2: Compute rolling volatility metrics
    # ----------------------------------------------------------
    print("Computing volatility metrics...")

    # Rolling volatility (20-bar and 5-bar windows)
    df["Rolling_Vol"]    = compute_rolling_volatility(df["Log_Return"], window=20)
    df["Rolling_Vol_5"]  = compute_rolling_volatility(df["Log_Return"], window=5)

    # EWM volatility (reacts faster to sudden moves)
    df["EWM_Vol"]        = compute_ewm_volatility(df["Log_Return"], span=20)

    # Annualized realized volatility
    df["Realized_Vol"]   = compute_realized_volatility(df["Log_Return"], window=20)

    # ----------------------------------------------------------
    # STEP 3: Compute Z-scores
    # ----------------------------------------------------------
    print("Computing Z-scores...")

    df["Return_Zscore"] = compute_return_zscore(df, window=20)
    df["Volume_Zscore"] = compute_volume_zscore(df, window=20)
    df["Spread_Zscore"] = compute_spread_zscore(df, window=20)

    # ----------------------------------------------------------
    # STEP 4: Classify volatility regimes
    # ----------------------------------------------------------
    print("Classifying volatility regimes...")
    df["Vol_Regime"] = classify_volatility_regime(df["Return_Zscore"])

    # ----------------------------------------------------------
    # STEP 5: Detect high-volatility events
    # ----------------------------------------------------------
    print("Detecting high-volatility events...")
    events = detect_volatility_events(df, return_z_threshold=2.5, volume_z_threshold=1.0)

    # Add event type back to main dataframe
    df["Event_Type"] = np.nan
    df.loc[events.index, "Event_Type"] = events["Event_Type"]

    # ----------------------------------------------------------
    # STEP 6: Spread-volatility correlation
    # ----------------------------------------------------------
    df["Spread_Vol_Corr"] = compute_spread_volatility_correlation(df, window=30)

    # ----------------------------------------------------------
    # STEP 7: Print summary
    # ----------------------------------------------------------
    print_volatility_summary(df)

    # ----------------------------------------------------------
    # STEP 8: Show top volatile bars
    # ----------------------------------------------------------
    print("--- Top 10 most volatile bars (by |Return Z-score|) ---")
    top_volatile = df[["Open", "Close", "Volume", "Log_Return",
                        "Return_Zscore", "Realized_Vol", "Vol_Regime"]]\
                   .reindex(df["Return_Zscore"].abs().nlargest(10).index)\
                   .sort_values("Return_Zscore", key=abs, ascending=False)
    print(top_volatile.to_string())

    # ----------------------------------------------------------
    # STEP 9: Show detected events
    # ----------------------------------------------------------
    print(f"\n--- High-Volatility Events ---")
    if len(events) > 0:
        event_cols = ["Open", "Close", "Volume", "Log_Return",
                      "Return_Zscore", "Volume_Zscore", "Event_Type"]
        print(events[event_cols].to_string())
    else:
        print("No events detected. Try lowering the thresholds.")

    # ----------------------------------------------------------
    # STEP 10: Show spread-volatility relationship
    # ----------------------------------------------------------
    print(f"\n--- Spread vs Volatility (sample) ---")
    sample_cols = ["Avg_Spread", "Rolling_Vol", "Spread_Vol_Corr", "Vol_Regime"]
    print(df[sample_cols].dropna().head(10).to_string())

    avg_corr = df["Spread_Vol_Corr"].dropna().mean()
    print(f"\nAverage spread-volatility correlation : {avg_corr:.4f}")
    print("(Positive value confirms: higher volatility = wider spread)")

    # ----------------------------------------------------------
    # STEP 11: Save enriched dataset
    # ----------------------------------------------------------
    output_path = "data/ohlcv_with_volatility.csv"
    df.to_csv(output_path)
    print(f"\nSaved enriched dataset to {output_path}")
    print("This file will be used as input for Phase 3 (Bid-Ask & OFI Analysis).")