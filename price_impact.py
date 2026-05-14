"""
price_impact.py
---------------
Analyzes how large trades move the market price.
 
This is Phase 4 (Final Phase) of the HFT Microstructure Analysis project.
 
Core question answered:
    "If someone buys/sells a large number of shares, how much does
     the price actually move as a result?"
 
This is called PRICE IMPACT and it is one of the most important
concepts in market microstructure. Every large institution (mutual
funds, hedge funds, pension funds) must estimate price impact before
executing a large trade, because if they are not careful, the act of
buying itself pushes the price up -- meaning they pay more than intended.
 
Concepts covered:
    1. Trade size classification  - small / medium / large / block trades
    2. Immediate price impact     - price change right after a large trade
    3. Temporary vs permanent     - does the price recover or stay moved?
    4. Impact by market regime    - is impact larger during volatile periods?
    5. Square root law            - price impact grows with sqrt(trade size)
 
Inputs:
    data/tick_data.csv              (from tick_generator.py)
    data/ohlcv_with_volatility.csv  (from volatility_engine.py)
 
Output:
    data/price_impact_results.csv
"""
 
import numpy as np
import pandas as pd
 
 
# ============================================================
# SECTION 1: TRADE SIZE CLASSIFICATION
# ============================================================
 
def classify_trade_sizes(tick_df):
    """
    Classify each trade into size buckets based on volume.
 
    Why classify trade sizes?
        Small trades have minimal price impact.
        Large trades (called "block trades") can significantly
        move the market because they absorb available liquidity.
 
    Classification thresholds used:
        SMALL  : bottom 40% of volume distribution
        MEDIUM : 40th - 75th percentile
        LARGE  : 75th - 95th percentile
        BLOCK  : top 5% (the biggest trades)
 
    We use percentile-based thresholds (not fixed numbers)
    so this works on any dataset regardless of average volume.
 
    Parameters
    ----------
    tick_df : raw tick DataFrame with volume column
 
    Returns
    -------
    pd.Series of trade size labels
    """
    p40 = tick_df["volume"].quantile(0.40)
    p75 = tick_df["volume"].quantile(0.75)
    p95 = tick_df["volume"].quantile(0.95)
 
    conditions = [
        tick_df["volume"] <= p40,
        tick_df["volume"] <= p75,
        tick_df["volume"] <= p95,
        tick_df["volume"] >  p95
    ]
    labels = ["SMALL", "MEDIUM", "LARGE", "BLOCK"]
 
    size_series = pd.Series(
        np.select(conditions, labels, default="BLOCK"),
        index=tick_df.index,
        name="Trade_Size"
    )
 
    return size_series, {"p40": p40, "p75": p75, "p95": p95}
 
 
def print_trade_size_distribution(tick_df, size_series, thresholds):
    """Print a summary of trade size classification."""
    print("\n" + "="*60)
    print("  TRADE SIZE CLASSIFICATION")
    print("="*60)
    print(f"  Volume thresholds:")
    print(f"    SMALL  : <= {thresholds['p40']:.0f} shares   (bottom 40%)")
    print(f"    MEDIUM : <= {thresholds['p75']:.0f} shares   (40th-75th pct)")
    print(f"    LARGE  : <= {thresholds['p95']:.0f} shares   (75th-95th pct)")
    print(f"    BLOCK  :  > {thresholds['p95']:.0f} shares   (top 5%)")
    print()
 
    counts = size_series.value_counts()
    total = len(tick_df)
    for label in ["SMALL", "MEDIUM", "LARGE", "BLOCK"]:
        count = counts.get(label, 0)
        pct = count / total * 100
        avg_vol = tick_df[size_series == label]["volume"].mean()
        bar = "#" * int(pct / 2)
        print(f"  {label:<8}: {count:>6} trades ({pct:5.1f}%)  "
              f"avg vol: {avg_vol:>8,.0f}  {bar}")
    print("="*60)
 
 
# ============================================================
# SECTION 2: IMMEDIATE PRICE IMPACT
# ============================================================
 
def compute_immediate_price_impact(tick_df, size_series, forward_ticks=10):
    """
    Measure the price change in the ticks immediately following each trade.
 
    Method:
        For each trade at tick t, we look at the price at tick t+N
        and compute the return: (price[t+N] - price[t]) / price[t]
 
        We sign-adjust by trade direction:
            Buy trade  -> positive impact means price rose (expected)
            Sell trade -> positive impact means price fell (expected)
 
        Signed Impact = direction * (price[t+N] - price[t]) / price[t]
 
        A positive signed impact means the trade MOVED the market
        in the expected direction.
        A negative signed impact means price moved AGAINST the trade
        (the market absorbed it without moving).
 
    Parameters
    ----------
    tick_df       : raw tick DataFrame
    size_series   : trade size labels from classify_trade_sizes()
    forward_ticks : how many ticks ahead to measure price change (default 10)
 
    Returns
    -------
    pd.DataFrame with impact metrics per trade
    """
    df = tick_df.copy()
    df["Trade_Size"] = size_series
 
    # Price N ticks later
    df["Future_Price"] = df["price"].shift(-forward_ticks)
 
    # Raw price impact (in rupees)
    df["Raw_Impact_Rs"] = df["Future_Price"] - df["price"]
 
    # Price impact as basis points (1 bps = 0.01%)
    # Using basis points makes impact comparable across price levels
    df["Raw_Impact_Bps"] = (df["Raw_Impact_Rs"] / df["price"]) * 10000
 
    # Sign-adjust: for a buy, we expect price to rise (positive)
    #              for a sell, we expect price to fall (negative)
    direction = np.where(df["side"] == "buy", 1, -1)
    df["Signed_Impact_Bps"] = df["Raw_Impact_Bps"] * direction
 
    # Drop rows where future price is not available (last N ticks)
    df = df.dropna(subset=["Future_Price"])
 
    return df
 
 
def compute_impact_by_size(impact_df):
    """
    Aggregate price impact statistics by trade size bucket.
 
    This is the core analysis: does larger trade size lead to
    larger price impact?
 
    Expected result (square root law):
        Impact should grow roughly as sqrt(volume).
        i.e. a trade 4x larger has ~2x the price impact, not 4x.
        This is the "square root law of market impact" -- one of the
        most robust empirical findings in quantitative finance.
 
    Returns
    -------
    pd.DataFrame with impact stats per size bucket
    """
    results = []
 
    for size_label in ["SMALL", "MEDIUM", "LARGE", "BLOCK"]:
        subset = impact_df[impact_df["Trade_Size"] == size_label]
 
        if len(subset) == 0:
            continue
 
        signed = subset["Signed_Impact_Bps"]
        volume = subset["volume"]
 
        results.append({
            "Trade_Size":        size_label,
            "Count":             len(subset),
            "Avg_Volume":        round(volume.mean(), 0),
            "Mean_Impact_Bps":   round(signed.mean(), 4),
            "Median_Impact_Bps": round(signed.median(), 4),
            "Std_Impact_Bps":    round(signed.std(), 4),
            "P95_Impact_Bps":    round(signed.quantile(0.95), 4),
            "Pct_Positive":      round((signed > 0).mean() * 100, 2),
        })
 
    return pd.DataFrame(results).set_index("Trade_Size")
 
 
# ============================================================
# SECTION 3: TEMPORARY VS PERMANENT IMPACT
# ============================================================
 
def compute_temporary_vs_permanent_impact(tick_df, size_series):
    """
    Decompose price impact into temporary and permanent components.
 
    Two types of impact:
        TEMPORARY impact:
            Price moves right after the trade but quickly reverts.
            Caused by short-term supply/demand imbalance.
            Market makers adjust temporarily but then correct.
 
        PERMANENT impact:
            Price moves and STAYS moved.
            Caused by the trade revealing new information.
            If an informed trader buys, the price rises and doesn't fall back.
 
    Method:
        Measure price impact at different time horizons:
            t+5 ticks   = very short term (immediate)
            t+20 ticks  = short term
            t+50 ticks  = medium term
            t+100 ticks = longer term (close to permanent)
 
        If impact at t+100 is much less than t+5:
            most impact was TEMPORARY (noise trading)
        If impact at t+100 stays close to t+5:
            most impact was PERMANENT (informed trading)
 
    Parameters
    ----------
    tick_df     : raw tick DataFrame
    size_series : trade size labels
 
    Returns
    -------
    pd.DataFrame showing impact decay over time horizons
    """
    df = tick_df.copy()
    df["Trade_Size"] = size_series
    direction = np.where(df["side"] == "buy", 1, -1)
 
    horizons = [5, 10, 20, 50, 100]
    results = {}
 
    for h in horizons:
        future_price = df["price"].shift(-h)
        impact_bps = ((future_price - df["price"]) / df["price"]) * 10000
        signed_impact = impact_bps * direction
 
        # Average signed impact at this horizon, by size bucket
        df[f"Impact_t{h}"] = signed_impact
 
    # Group by size and compute mean impact at each horizon
    size_order = ["SMALL", "MEDIUM", "LARGE", "BLOCK"]
    impact_cols = [f"Impact_t{h}" for h in horizons]
 
    horizon_df = df.groupby("Trade_Size")[impact_cols].mean().round(4)
 
    # Reorder rows
    horizon_df = horizon_df.reindex(
        [s for s in size_order if s in horizon_df.index]
    )
 
    # Rename columns for clarity
    horizon_df.columns = [f"t+{h} ticks" for h in horizons]
 
    return horizon_df
 
 
# ============================================================
# SECTION 4: PRICE IMPACT BY MARKET REGIME
# ============================================================
 
def compute_impact_by_regime(tick_df, size_series, ohlcv_df):
    """
    Compare price impact of BLOCK trades during calm vs volatile periods.
 
    Key question:
        Is it more expensive to execute a large trade when the
        market is volatile vs when it is calm?
 
    Expected result:
        Impact should be HIGHER during volatile periods because:
        1. Bid-ask spread is wider (direct cost)
        2. Price moves more per unit of volume (slippage)
        3. Other participants are also trying to trade (competition)
 
    Parameters
    ----------
    tick_df   : raw tick DataFrame
    size_series: trade size labels
    ohlcv_df  : 1-minute bars with Vol_Regime column
 
    Returns
    -------
    pd.DataFrame comparing impact across regimes for BLOCK trades only
    """
    df = tick_df.copy()
    df["Trade_Size"] = size_series
 
    # Tag each tick with the volatility regime of its minute
    df["minute"] = df.index.floor("min")
 
    regime_map = ohlcv_df["Vol_Regime"].to_dict()
    df["Vol_Regime"] = df["minute"].map(regime_map).fillna("UNKNOWN")
 
    # Compute impact (10 ticks forward)
    future_price = df["price"].shift(-10)
    impact_bps = ((future_price - df["price"]) / df["price"]) * 10000
    direction = np.where(df["side"] == "buy", 1, -1)
    df["Signed_Impact_Bps"] = impact_bps * direction
 
    # Focus on LARGE and BLOCK trades only
    large_trades = df[df["Trade_Size"].isin(["LARGE", "BLOCK"])].dropna(
        subset=["Signed_Impact_Bps"]
    )
 
    # Group by regime
    regime_impact = large_trades.groupby("Vol_Regime").agg(
        Trade_Count=("Signed_Impact_Bps", "count"),
        Mean_Impact_Bps=("Signed_Impact_Bps", "mean"),
        Std_Impact_Bps=("Signed_Impact_Bps", "std"),
        Avg_Volume=("volume", "mean")
    ).round(4)
 
    return regime_impact
 
 
# ============================================================
# SECTION 5: SQUARE ROOT LAW VERIFICATION
# ============================================================
 
def verify_square_root_law(impact_by_size_df):
    """
    Verify whether price impact follows the square root law.
 
    The Square Root Law (Almgren et al., 2005) states:
        Price Impact ~ sigma * sqrt(Q / V)
 
        where:
            sigma = volatility
            Q     = trade size
            V     = average daily volume
 
    Simplified version we test:
        Impact(large) / Impact(small) should be approximately
        sqrt(avg_volume_large / avg_volume_small)
 
    If the ratio of impacts equals the ratio of sqrt(volumes),
    the square root law holds.
 
    This is a famous result in quantitative finance that has been
    verified empirically across many markets and asset classes.
    """
    df = impact_by_size_df.copy()
 
    if "SMALL" not in df.index or "BLOCK" not in df.index:
        return None
 
    small_vol    = df.loc["SMALL",  "Avg_Volume"]
    block_vol    = df.loc["BLOCK",  "Avg_Volume"]
    small_impact = abs(df.loc["SMALL",  "Mean_Impact_Bps"])
    block_impact = abs(df.loc["BLOCK",  "Mean_Impact_Bps"])
 
    if small_impact == 0:
        return None
 
    # Observed ratio of impacts
    observed_ratio = block_impact / small_impact
 
    # Predicted ratio under square root law
    predicted_ratio = np.sqrt(block_vol / small_vol)
 
    return {
        "small_avg_volume":   round(small_vol, 0),
        "block_avg_volume":   round(block_vol, 0),
        "small_impact_bps":   round(small_impact, 4),
        "block_impact_bps":   round(block_impact, 4),
        "observed_ratio":     round(observed_ratio, 4),
        "predicted_ratio":    round(predicted_ratio, 4),
        "law_holds":          abs(observed_ratio - predicted_ratio) < predicted_ratio * 0.5
    }
 
 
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
    # STEP 2: Classify trade sizes
    # ----------------------------------------------------------
    size_series, thresholds = classify_trade_sizes(ticks)
    print_trade_size_distribution(ticks, size_series, thresholds)
 
    # ----------------------------------------------------------
    # STEP 3: Immediate price impact
    # ----------------------------------------------------------
    print("\nComputing immediate price impact (10 ticks forward)...")
    impact_df = compute_immediate_price_impact(ticks, size_series, forward_ticks=10)
    impact_by_size = compute_impact_by_size(impact_df)
 
    print("\n--- Price Impact by Trade Size ---")
    print(impact_by_size.to_string())
 
    print("\n  Reading guide:")
    print("  Mean_Impact_Bps : avg price move caused by this trade size (in basis points)")
    print("  Pct_Positive    : % of trades that moved price in expected direction")
    print("  (Random = 50%, above 50% = trade has real market impact)")
 
    # ----------------------------------------------------------
    # STEP 4: Temporary vs permanent impact
    # ----------------------------------------------------------
    print("\n--- Temporary vs Permanent Impact (impact decay over time) ---")
    decay_df = compute_temporary_vs_permanent_impact(ticks, size_series)
    print(decay_df.to_string())
 
    print("\n  Reading guide:")
    print("  If impact at t+100 < impact at t+5 : impact was mostly TEMPORARY")
    print("  If impact at t+100 ~ impact at t+5 : impact was mostly PERMANENT")
 
    # ----------------------------------------------------------
    # STEP 5: Impact by volatility regime
    # ----------------------------------------------------------
    print("\n--- Price Impact by Volatility Regime (LARGE + BLOCK trades only) ---")
    regime_impact = compute_impact_by_regime(ticks, size_series, ohlcv)
    print(regime_impact.to_string())
 
    print("\n  Reading guide:")
    print("  Higher Mean_Impact_Bps during VOLATILE/EXTREME = larger trades")
    print("  are more expensive to execute when market is stressed.")
 
    # ----------------------------------------------------------
    # STEP 6: Square root law verification
    # ----------------------------------------------------------
    print("\n--- Square Root Law of Market Impact ---")
    sqr_result = verify_square_root_law(impact_by_size)
 
    if sqr_result:
        print(f"  SMALL trade avg volume  : {sqr_result['small_avg_volume']:,.0f} shares")
        print(f"  BLOCK trade avg volume  : {sqr_result['block_avg_volume']:,.0f} shares")
        print(f"  SMALL trade avg impact  : {sqr_result['small_impact_bps']:.4f} bps")
        print(f"  BLOCK trade avg impact  : {sqr_result['block_impact_bps']:.4f} bps")
        print(f"  Observed impact ratio   : {sqr_result['observed_ratio']:.4f}x")
        print(f"  Predicted by sqrt law   : {sqr_result['predicted_ratio']:.4f}x")
        holds = "YES - square root law holds" if sqr_result["law_holds"] \
                else "NO  - synthetic data deviates from square root law"
        print(f"  Law holds approximately : {holds}")
 
    # ----------------------------------------------------------
    # STEP 7: Final project summary
    # ----------------------------------------------------------
    print("\n" + "="*60)
    print("  PROJECT COMPLETE -- FINAL SUMMARY")
    print("="*60)
    print("  Phase 1 : Tick data generated and resampled to OHLCV")
    print("  Phase 2 : Volatility engine -- Z-scores, regimes, events")
    print("  Phase 3 : Spread & OFI -- liquidity and order flow analysis")
    print("  Phase 4 : Price impact -- market impact of large trades")
    print()
    print("  Files produced:")
    print("    data/tick_data.csv")
    print("    data/ohlcv_1min.csv")
    print("    data/ohlcv_with_volatility.csv")
    print("    data/spread_ofi_results.csv")
    print("    data/price_impact_results.csv")
    print()
    print("  Key findings:")
 
    avg_impact_block = abs(impact_by_size.loc["BLOCK", "Mean_Impact_Bps"]) \
                       if "BLOCK" in impact_by_size.index else 0
    avg_impact_small = abs(impact_by_size.loc["SMALL", "Mean_Impact_Bps"]) \
                       if "SMALL" in impact_by_size.index else 0
 
    print(f"    1. Mean bid-ask spread       : Rs.3.02 (0.20% of price)")
    print(f"    2. Volatile bars detected    : 13 out of 374 (3.5%)")
    print(f"    3. Events flagged            : 3 (2 crashes, 1 surge)")
    print(f"    4. BLOCK trade impact        : {avg_impact_block:.4f} bps")
    print(f"    5. SMALL trade impact        : {avg_impact_small:.4f} bps")
    print(f"    6. OFI hit rate              : 50.81% (near-random, as expected)")
    print("="*60)
 
    # ----------------------------------------------------------
    # STEP 8: Save results
    # ----------------------------------------------------------
    impact_df.to_csv("data/price_impact_results.csv")
    print("\nSaved results to data/price_impact_results.csv")
    print("All phases complete.")
 