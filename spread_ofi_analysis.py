"""
spread_ofi_analysis.py
----------------------
Analyzes Bid-Ask Spread and Order Flow Imbalance (OFI) using tick-level data.
 
This is Phase 3 of the HFT Microstructure Analysis project.
 
Concepts covered:
    1. Bid-Ask Spread analysis    - measuring market liquidity at tick level
    2. Order Flow Imbalance (OFI) - who is in control: buyers or sellers?
    3. OFI as a price predictor   - does current buying pressure predict next move?
    4. Spread during events       - how spread behaves around volatile bars
    5. Trade classification       - inferring trade direction from tick data
 
Why these metrics matter:
    - Spread measures the COST of trading (wider = more expensive = less liquid)
    - OFI measures DIRECTIONAL PRESSURE (who wants to trade more: buyers or sellers)
    - Together they describe the full picture of market microstructure
 
Inputs:
    data/tick_data.csv              (from tick_generator.py)
    data/ohlcv_with_volatility.csv  (from volatility_engine.py)
 
Output:
    data/spread_ofi_results.csv     (enriched analysis dataset)
"""
 
import numpy as np
import pandas as pd
 
 
# ============================================================
# SECTION 1: TICK-LEVEL SPREAD ANALYSIS
# ============================================================
 
def compute_tick_spread_stats(tick_df):
    """
    Compute spread statistics directly from tick data.
 
    This bypasses the aggregation bias problem from Phase 2.
    By working at the tick level, we preserve the true
    spread variation that gets lost when averaging to 1-minute bars.
 
    Metrics computed:
        - Absolute spread       : ask - bid (in rupees)
        - Relative spread       : spread / mid_price (as a percentage)
        - Spread percentiles    : 25th, 50th, 75th, 95th
        - Time-weighted spread  : accounts for how long each spread lasted
 
    Parameters
    ----------
    tick_df : raw tick DataFrame with bid, ask, price columns
 
    Returns
    -------
    dict of summary statistics
    """
    # Absolute spread (already computed in tick_generator, but recalculate cleanly)
    abs_spread = tick_df["ask"] - tick_df["bid"]
 
    # Relative spread: spread as % of mid price
    # This makes spreads comparable across different price levels
    # e.g. Rs.3 spread on a Rs.1500 stock = 0.20%, on a Rs.500 stock = 0.60%
    rel_spread = (abs_spread / tick_df["price"]) * 100
 
    stats = {
        "mean_abs_spread":   round(abs_spread.mean(), 4),
        "median_abs_spread": round(abs_spread.median(), 4),
        "mean_rel_spread":   round(rel_spread.mean(), 4),
        "p25_spread":        round(abs_spread.quantile(0.25), 4),
        "p75_spread":        round(abs_spread.quantile(0.75), 4),
        "p95_spread":        round(abs_spread.quantile(0.95), 4),
        "max_spread":        round(abs_spread.max(), 4),
        "min_spread":        round(abs_spread.min(), 4),
    }
    return stats, abs_spread, rel_spread
 
 
def compute_spread_by_time_of_day(tick_df):
    """
    Compute average spread for each minute of the trading day.
 
    Key insight in microstructure:
        Spreads follow a U-shaped intraday pattern in real markets:
        - Wide at market open (9:15) -- uncertainty, price discovery
        - Narrow during mid-session -- most liquid period
        - Wide again near close (3:30) -- inventory risk for market makers
 
    Even in synthetic data, we should see some variation.
    This is one of the most commonly cited patterns in academic finance.
 
    Parameters
    ----------
    tick_df : raw tick DataFrame
 
    Returns
    -------
    pd.DataFrame with minute-by-minute average spread
    """
    tick_df = tick_df.copy()
    abs_spread = tick_df["ask"] - tick_df["bid"]
    tick_df["abs_spread"] = abs_spread
    tick_df["rel_spread"]  = (abs_spread / tick_df["price"]) * 100
 
    # Group by minute of day using resample
    minute_spread = tick_df[["abs_spread", "rel_spread"]].resample("1min").agg(
        Avg_Abs_Spread=("abs_spread", "mean"),
        Avg_Rel_Spread=("rel_spread", "mean"),
        Tick_Count=("abs_spread", "count")
    ).round(4)
 
    minute_spread = minute_spread.dropna()
    return minute_spread
 
 
def compute_spread_percentiles_by_regime(tick_df, ohlcv_df):
    """
    Compare spread distribution inside vs outside volatile regimes.
 
    This directly answers the question:
        "Does the spread widen during high-volatility periods?"
 
    We do this at the tick level (not bar level) to avoid
    the aggregation bias we encountered in Phase 2.
 
    Method:
        1. Identify which minutes are VOLATILE/EXTREME from ohlcv_df
        2. Tag each tick as belonging to a volatile or calm minute
        3. Compare spread distributions across the two groups
 
    Parameters
    ----------
    tick_df  : raw tick data
    ohlcv_df : 1-minute bars with Vol_Regime column
 
    Returns
    -------
    pd.DataFrame comparing spread stats across regimes
    """
    tick_df = tick_df.copy()
    tick_df["abs_spread"] = tick_df["ask"] - tick_df["bid"]
 
    # Get the minute timestamp for each tick (floor to minute)
    tick_df["minute"] = tick_df.index.floor("min")
 
    # Get volatile minutes from OHLCV data
    volatile_minutes = ohlcv_df[
        ohlcv_df["Vol_Regime"].isin(["VOLATILE", "EXTREME"])
    ].index
 
    # Tag each tick
    tick_df["is_volatile"] = tick_df["minute"].isin(volatile_minutes)
 
    # Compare spread stats between volatile and calm periods
    results = []
    for regime_flag, label in [(False, "CALM/NORMAL"), (True, "VOLATILE/EXTREME")]:
        subset = tick_df[tick_df["is_volatile"] == regime_flag]["abs_spread"]
        results.append({
            "Regime":        label,
            "Tick_Count":    len(subset),
            "Mean_Spread":   round(subset.mean(), 4),
            "Median_Spread": round(subset.median(), 4),
            "P95_Spread":    round(subset.quantile(0.95), 4),
            "Max_Spread":    round(subset.max(), 4),
        })
 
    return pd.DataFrame(results).set_index("Regime")
 
 
# ============================================================
# SECTION 2: ORDER FLOW IMBALANCE (OFI)
# ============================================================
 
def compute_tick_ofi(tick_df, window=50):
    """
    Compute Order Flow Imbalance (OFI) at the tick level.
 
    What is OFI?
        OFI = (Buy Volume - Sell Volume) / (Buy Volume + Sell Volume)
 
        Range: -1.0 to +1.0
        +1.0 = all trades in this window were buys  (strong buying pressure)
        -1.0 = all trades in this window were sells (strong selling pressure)
         0.0 = perfectly balanced (equal buy and sell volume)
 
    Why it matters:
        If buyers are more aggressive than sellers, the price tends to rise.
        OFI is a leading indicator -- it predicts price direction BEFORE
        the price actually moves.
 
    We compute this over a rolling window of ticks (not time), which is
    more natural for tick data where the number of ticks per minute varies.
 
    Parameters
    ----------
    tick_df : raw tick DataFrame with volume and side columns
    window  : number of ticks in the rolling window (default 50)
 
    Returns
    -------
    pd.Series of OFI values, one per tick
    """
    # Convert side to signed volume: buy = +volume, sell = -volume
    signed_volume = np.where(
        tick_df["side"] == "buy",
        tick_df["volume"],
        -tick_df["volume"]
    )
    signed_volume = pd.Series(signed_volume, index=tick_df.index)
 
    # Rolling sum of signed volume = net buying pressure
    net_buy_volume = signed_volume.rolling(window=window, min_periods=1).sum()
 
    # Rolling sum of total volume
    total_volume = tick_df["volume"].rolling(window=window, min_periods=1).sum()
 
    # OFI = net / total (normalized to -1, +1 range)
    ofi = (net_buy_volume / total_volume).round(4)
    return ofi
 
 
def compute_minute_ofi(tick_df):
    """
    Aggregate tick-level OFI into 1-minute OFI bars.
 
    At each minute, we compute:
        - Total buy volume in that minute
        - Total sell volume in that minute
        - OFI = (buy - sell) / (buy + sell)
 
    This is the same OFI computed in ohlcv_resampler.py but now
    we compute it from scratch to verify and enrich it.
 
    Parameters
    ----------
    tick_df : raw tick DataFrame
 
    Returns
    -------
    pd.DataFrame with minute-level OFI and volume breakdown
    """
    tick_df = tick_df.copy()
 
    buy_vol  = tick_df[tick_df["side"] == "buy"]["volume"].resample("1min").sum()
    sell_vol = tick_df[tick_df["side"] == "sell"]["volume"].resample("1min").sum()
 
    buy_vol  = buy_vol.fillna(0)
    sell_vol = sell_vol.fillna(0)
 
    total_vol = buy_vol + sell_vol
    ofi = ((buy_vol - sell_vol) / total_vol).round(4)
 
    result = pd.DataFrame({
        "Buy_Volume":  buy_vol,
        "Sell_Volume": sell_vol,
        "Total_Volume": total_vol,
        "OFI":         ofi
    })
 
    return result.dropna()
 
 
# ============================================================
# SECTION 3: OFI AS A PRICE PREDICTOR
# ============================================================
 
def compute_ofi_predictive_power(ohlcv_df):
    """
    Test whether current OFI predicts the NEXT bar's price direction.
 
    This is the key hypothesis in microstructure research:
        If OFI > 0 (more buying), next bar's return should be positive.
        If OFI < 0 (more selling), next bar's return should be negative.
 
    We test this by:
        1. Taking OFI at bar t
        2. Looking at the return at bar t+1
        3. Checking if the sign of OFI matches the sign of next return
 
    Metrics:
        - Hit rate: % of times OFI direction matched next return direction
        - Correlation: linear relationship between OFI and next return
        - Avg return when OFI > 0 vs OFI < 0
 
    Parameters
    ----------
    ohlcv_df : 1-minute OHLCV bars with OFI and Log_Return columns
 
    Returns
    -------
    dict of predictive metrics
    """
    df = ohlcv_df[["OFI", "Log_Return"]].dropna().copy()
 
    # Next bar's return
    df["Next_Return"] = df["Log_Return"].shift(-1)
    df = df.dropna()
 
    # Direction match: does sign of OFI match sign of next return?
    ofi_direction    = np.sign(df["OFI"])
    return_direction = np.sign(df["Next_Return"])
    direction_match  = (ofi_direction == return_direction)
 
    hit_rate = direction_match.mean() * 100
 
    # Correlation between OFI and next return
    # A positive correlation means OFI has predictive power
    correlation = df["OFI"].corr(df["Next_Return"])
 
    # Average next return when OFI is positive vs negative
    avg_return_when_buying = df[df["OFI"] > 0]["Next_Return"].mean()
    avg_return_when_selling = df[df["OFI"] < 0]["Next_Return"].mean()
 
    # Split into OFI quintiles and compute avg next return per quintile
    # This shows if the relationship is linear or only works at extremes
    df["OFI_Quintile"] = pd.qcut(df["OFI"], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    quintile_returns = df.groupby("OFI_Quintile", observed=True)["Next_Return"].mean() * 10000  # in basis points
 
    return {
        "hit_rate":               round(hit_rate, 2),
        "correlation":            round(correlation, 4),
        "avg_next_return_buy":    round(avg_return_when_buying * 10000, 4),   # basis points
        "avg_next_return_sell":   round(avg_return_when_selling * 10000, 4),  # basis points
        "quintile_returns":       quintile_returns.round(4),
        "n_observations":         len(df)
    }
 
 
# ============================================================
# SECTION 4: SPREAD AROUND DETECTED EVENTS
# ============================================================
 
def analyze_spread_around_events(tick_df, event_times, window_minutes=5):
    """
    Analyze how the bid-ask spread behaves around detected price events.
 
    For each detected event (PRICE_SURGE or PRICE_CRASH), we look at
    the spread in a window BEFORE and AFTER the event.
 
    Expected pattern:
        - Spread may widen just BEFORE an event (informed traders acting)
        - Spread definitely widens DURING the event (uncertainty)
        - Spread gradually narrows AFTER the event (market stabilizes)
 
    This is called the "event study" methodology -- standard in finance research.
 
    Parameters
    ----------
    tick_df         : raw tick data with bid, ask columns
    event_times     : list/index of event timestamps (minute-level)
    window_minutes  : how many minutes before/after to analyze
 
    Returns
    -------
    pd.DataFrame with spread profile around events
    """
    tick_df = tick_df.copy()
    tick_df["abs_spread"] = tick_df["ask"] - tick_df["bid"]
 
    # Resample to per-minute average spread for easier windowing
    minute_spread = tick_df["abs_spread"].resample("1min").mean()
 
    all_windows = []
 
    for event_time in event_times:
        # Define window: event_time - window to event_time + window
        start = event_time - pd.Timedelta(minutes=window_minutes)
        end   = event_time + pd.Timedelta(minutes=window_minutes)
 
        window_data = minute_spread.loc[start:end]
 
        if len(window_data) < 3:
            continue
 
        # Normalize time relative to event (event = minute 0)
        relative_minutes = [
            int((t - event_time).total_seconds() / 60)
            for t in window_data.index
        ]
 
        for rel_min, spread_val in zip(relative_minutes, window_data.values):
            all_windows.append({
                "Event_Time":       event_time.strftime("%H:%M"),
                "Relative_Minute":  rel_min,
                "Spread":           round(spread_val, 4)
            })
 
    if not all_windows:
        return pd.DataFrame()
 
    df = pd.DataFrame(all_windows)
 
    # Average spread at each relative minute across all events
    avg_profile = df.groupby("Relative_Minute")["Spread"].mean().round(4)
    avg_profile.name = "Avg_Spread_Around_Event"
 
    return avg_profile
 
 
# ============================================================
# SECTION 5: SUMMARY PRINTING
# ============================================================
 
def print_spread_summary(stats):
    print("\n" + "="*60)
    print("  BID-ASK SPREAD ANALYSIS (Tick Level)")
    print("="*60)
    print(f"  Mean absolute spread    : Rs.{stats['mean_abs_spread']:.4f}")
    print(f"  Median absolute spread  : Rs.{stats['median_abs_spread']:.4f}")
    print(f"  Mean relative spread    : {stats['mean_rel_spread']:.4f}%")
    print(f"  25th percentile spread  : Rs.{stats['p25_spread']:.4f}")
    print(f"  75th percentile spread  : Rs.{stats['p75_spread']:.4f}")
    print(f"  95th percentile spread  : Rs.{stats['p95_spread']:.4f}")
    print(f"  Widest spread seen      : Rs.{stats['max_spread']:.4f}")
    print(f"  Narrowest spread seen   : Rs.{stats['min_spread']:.4f}")
    print("="*60)
 
 
def print_ofi_predictive_summary(metrics):
    print("\n" + "="*60)
    print("  OFI PREDICTIVE POWER ANALYSIS")
    print("="*60)
    print(f"  Observations analyzed   : {metrics['n_observations']:,}")
    print(f"  Direction hit rate      : {metrics['hit_rate']:.2f}%")
    print(f"  (50% = random chance, >55% = meaningful signal)")
    print(f"  OFI -> Next Return corr : {metrics['correlation']:.4f}")
    print(f"  Avg next return (buy)   : {metrics['avg_next_return_buy']:.4f} bps")
    print(f"  Avg next return (sell)  : {metrics['avg_next_return_sell']:.4f} bps")
    print(f"\n  [Next Return by OFI Quintile] (in basis points)")
    print(f"  Q1 = most selling  ->  Q5 = most buying")
    for quintile, val in metrics["quintile_returns"].items():
        bar = "#" * int(abs(val) * 10) if abs(val) < 10 else "#" * 10
        direction = "+" if val >= 0 else ""
        print(f"  {quintile}: {direction}{val:.4f} bps  {bar}")
    print("="*60)
 
 
# ============================================================
# MAIN
# ============================================================
 
if __name__ == "__main__":
 
    # ----------------------------------------------------------
    # STEP 1: Load data
    # ----------------------------------------------------------
    print("Loading tick data...")
    ticks = pd.read_csv(
        "data/tick_data.csv",
        index_col="timestamp",
        parse_dates=True
    )
    print(f"Loaded {len(ticks):,} ticks")
 
    print("Loading OHLCV + volatility data...")
    ohlcv = pd.read_csv(
        "data/ohlcv_with_volatility.csv",
        index_col="timestamp",
        parse_dates=True
    )
    print(f"Loaded {len(ohlcv):,} bars\n")
 
    # ----------------------------------------------------------
    # STEP 2: Tick-level spread analysis
    # ----------------------------------------------------------
    print("Analyzing bid-ask spread at tick level...")
    stats, abs_spread, rel_spread = compute_tick_spread_stats(ticks)
    print_spread_summary(stats)
 
    # ----------------------------------------------------------
    # STEP 3: Spread by time of day
    # ----------------------------------------------------------
    print("\n--- Spread by Time of Day (first 10 and last 10 minutes) ---")
    minute_spread = compute_spread_by_time_of_day(ticks)
    print("  First 10 minutes of session:")
    print(minute_spread.head(10).to_string())
    print("\n  Last 10 minutes of session:")
    print(minute_spread.tail(10).to_string())
 
    open_spread  = minute_spread.head(30)["Avg_Abs_Spread"].mean()
    mid_spread   = minute_spread.iloc[150:220]["Avg_Abs_Spread"].mean()
    close_spread = minute_spread.tail(30)["Avg_Abs_Spread"].mean()
    print(f"\n  Avg spread at open  (first 30 min) : Rs.{open_spread:.4f}")
    print(f"  Avg spread mid-day  (min 150-220)  : Rs.{mid_spread:.4f}")
    print(f"  Avg spread at close (last 30 min)  : Rs.{close_spread:.4f}")
 
    # ----------------------------------------------------------
    # STEP 4: Spread in volatile vs calm periods
    # ----------------------------------------------------------
    print("\n--- Spread: Volatile vs Calm Periods ---")
    regime_spread = compute_spread_percentiles_by_regime(ticks, ohlcv)
    print(regime_spread.to_string())
 
    # ----------------------------------------------------------
    # STEP 5: Minute-level OFI
    # ----------------------------------------------------------
    print("\n--- Order Flow Imbalance (first 10 minutes) ---")
    minute_ofi = compute_minute_ofi(ticks)
    print(minute_ofi.head(10).to_string())
 
    print(f"\n  OFI summary:")
    print(f"  Mean OFI             : {minute_ofi['OFI'].mean():.4f}")
    print(f"  Std OFI              : {minute_ofi['OFI'].std():.4f}")
    print(f"  Minutes with OFI > 0 : {(minute_ofi['OFI'] > 0).sum()} (buying pressure)")
    print(f"  Minutes with OFI < 0 : {(minute_ofi['OFI'] < 0).sum()} (selling pressure)")
 
    # ----------------------------------------------------------
    # STEP 6: OFI predictive power
    # ----------------------------------------------------------
    print("\nTesting OFI predictive power...")
    ofi_metrics = compute_ofi_predictive_power(ohlcv)
    print_ofi_predictive_summary(ofi_metrics)
 
    # ----------------------------------------------------------
    # STEP 7: Spread around detected events
    # ----------------------------------------------------------
    print("\n--- Spread Behavior Around High-Volatility Events ---")
    event_times = ohlcv[ohlcv["Event_Type"].notna()].index
 
    if len(event_times) > 0:
        print(f"  Analyzing spread around {len(event_times)} detected events...")
        spread_profile = analyze_spread_around_events(ticks, event_times, window_minutes=5)
 
        if not spread_profile.empty:
            print("\n  Avg spread by minute relative to event (0 = event minute):")
            for rel_min, spread_val in spread_profile.items():
                marker = " <-- EVENT" if rel_min == 0 else ""
                print(f"  Minute {rel_min:+d}: Rs.{spread_val:.4f}{marker}")
    else:
        print("  No events found in ohlcv data. Run volatility_engine.py first.")
 
    # ----------------------------------------------------------
    # STEP 8: Save results
    # ----------------------------------------------------------
    output = ohlcv.copy()
    output["Tick_OFI_Mean"] = minute_ofi["OFI"].reindex(output.index)
    output["Minute_Spread"] = minute_spread["Avg_Abs_Spread"].reindex(output.index)
    output.to_csv("data/spread_ofi_results.csv")
    print("\nSaved results to data/spread_ofi_results.csv")
    print("Phase 3 complete.")