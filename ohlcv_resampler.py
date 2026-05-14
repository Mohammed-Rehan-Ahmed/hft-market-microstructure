"""
ohlcv_resampler.py
------------------
Converts raw tick-by-tick data into OHLCV (Open, High, Low, Close, Volume) bars.

OHLCV bars are the standard format used by every charting tool,
trading platform, and financial dataset in the world.

What each column means:
    Open   - first price in the time window
    High   - highest price in the time window
    Low    - lowest price in the time window
    Close  - last price in the time window
    Volume - total shares traded in the time window
    VWAP   - Volume-Weighted Average Price (what big institutions actually pay)
    Trades - number of individual ticks (transactions) in the window

This module demonstrates:
    - pandas resample() for time-based grouping
    - Custom aggregation functions with groupby
    - Working with DatetimeIndex
    - Computing VWAP (a real-world financial metric)
"""

import numpy as np
import pandas as pd


def build_ohlcv_bars(tick_df, frequency="1min"):
    """
    Convert tick data into OHLCV bars at a given frequency.

    Parameters
    ----------
    tick_df   : DataFrame with timestamp index and columns: price, volume, side
    frequency : pandas offset alias
                '1s'   = 1-second bars
                '5s'   = 5-second bars
                '1min' = 1-minute bars  (default)
                '5min' = 5-minute bars

    Returns
    -------
    pd.DataFrame with OHLCV + VWAP + trade count columns

    How resample() works:
        It groups all ticks that fall within the same time bucket,
        then applies aggregation functions to each group.
        e.g. for 1-minute bars, all ticks from 09:15:00 to 09:15:59
             become a single row with Open/High/Low/Close/Volume.
    """

    # ------------------------------------------------------------------
    # STEP 1: Core OHLCV aggregation using resample()
    #
    # resample(frequency) splits the index into equal time windows
    # agg() applies different functions to different columns
    # ------------------------------------------------------------------
    ohlcv = tick_df["price"].resample(frequency).agg(
        Open="first",    # first price in window
        High="max",      # highest price in window
        Low="min",       # lowest price in window
        Close="last"     # last price in window
    )

    # Volume: sum of all shares traded in the window
    ohlcv["Volume"] = tick_df["volume"].resample(frequency).sum()

    # Trade count: number of individual transactions
    ohlcv["Trades"] = tick_df["volume"].resample(frequency).count()

    # ------------------------------------------------------------------
    # STEP 2: Compute VWAP (Volume-Weighted Average Price)
    #
    # VWAP = sum(price * volume) / sum(volume)
    #
    # Why VWAP matters:
    #   Regular average treats a 1-share trade and a 10,000-share trade
    #   equally. VWAP weights by volume, so large trades matter more.
    #   Institutions compare their execution price to VWAP to measure
    #   how good their trading was.
    # ------------------------------------------------------------------
    tick_df = tick_df.copy()
    tick_df["price_x_volume"] = tick_df["price"] * tick_df["volume"]

    vwap_numerator   = tick_df["price_x_volume"].resample(frequency).sum()
    vwap_denominator = tick_df["volume"].resample(frequency).sum()

    ohlcv["VWAP"] = (vwap_numerator / vwap_denominator).round(4)

    # ------------------------------------------------------------------
    # STEP 3: Compute average bid-ask spread per bar
    # ------------------------------------------------------------------
    ohlcv["Avg_Spread"] = tick_df["spread"].resample(frequency).mean().round(4)

    # ------------------------------------------------------------------
    # STEP 4: Buy/sell volume split per bar
    #
    # This gives us a simple order flow imbalance indicator:
    # If Buy_Volume >> Sell_Volume in a bar, buying pressure is dominant
    # ------------------------------------------------------------------
    buy_mask  = tick_df["side"] == "buy"
    sell_mask = tick_df["side"] == "sell"

    ohlcv["Buy_Volume"]  = tick_df.loc[buy_mask,  "volume"].resample(frequency).sum()
    ohlcv["Sell_Volume"] = tick_df.loc[sell_mask, "volume"].resample(frequency).sum()

    # Fill NaN (bars with only buys or only sells)
    ohlcv[["Buy_Volume", "Sell_Volume"]] = \
        ohlcv[["Buy_Volume", "Sell_Volume"]].fillna(0).astype(int)

    # ------------------------------------------------------------------
    # STEP 5: Drop empty bars (market gaps, no trading)
    # ------------------------------------------------------------------
    ohlcv = ohlcv.dropna(subset=["Open", "Close"])

    # Round prices
    price_cols = ["Open", "High", "Low", "Close", "VWAP"]
    ohlcv[price_cols] = ohlcv[price_cols].round(2)

    return ohlcv


def compute_bar_returns(ohlcv_df):
    """
    Add return columns to an OHLCV DataFrame.

    Returns are the percentage change in price -- the fundamental
    unit of analysis in finance (not price levels).

    Why use returns instead of prices?
        Prices are non-stationary (they trend). Returns are approximately
        stationary and comparable across different stocks and time periods.
    """
    df = ohlcv_df.copy()

    # Simple return: (Close_t - Close_{t-1}) / Close_{t-1}
    df["Return"] = df["Close"].pct_change().round(6)

    # Log return: ln(Close_t / Close_{t-1})
    # Log returns are additive across time -- easier to work with mathematically
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1)).round(6)

    # Bar range as a fraction of price (measures intrabar volatility)
    df["Range_Pct"] = ((df["High"] - df["Low"]) / df["Close"]).round(6)

    # Order flow imbalance per bar (ranges from -1 to +1)
    # +1 = all buying, -1 = all selling, 0 = balanced
    total_vol = df["Buy_Volume"] + df["Sell_Volume"]
    df["OFI"] = ((df["Buy_Volume"] - df["Sell_Volume"]) / total_vol).round(4)

    return df


def print_ohlcv_summary(ohlcv_df, frequency_label="1-minute"):
    """Print a readable summary of the OHLCV bars."""
    print(f"\n{'='*55}")
    print(f"  OHLCV Summary -- {frequency_label} bars")
    print(f"{'='*55}")
    print(f"  Total bars         : {len(ohlcv_df):,}")
    print(f"  Time range         : {ohlcv_df.index[0].strftime('%H:%M:%S')} -> "
          f"{ohlcv_df.index[-1].strftime('%H:%M:%S')}")
    print(f"  Opening price      : Rs.{ohlcv_df['Open'].iloc[0]:.2f}")
    print(f"  Closing price      : Rs.{ohlcv_df['Close'].iloc[-1]:.2f}")
    print(f"  Session high       : Rs.{ohlcv_df['High'].max():.2f}")
    print(f"  Session low        : Rs.{ohlcv_df['Low'].min():.2f}")
    day_return = (ohlcv_df['Close'].iloc[-1] / ohlcv_df['Open'].iloc[0] - 1) * 100
    print(f"  Day return         : {day_return:+.2f}%")
    print(f"  Avg volume/bar     : {ohlcv_df['Volume'].mean():,.0f} shares")
    print(f"  Avg spread         : Rs.{ohlcv_df['Avg_Spread'].mean():.4f}")
    print(f"  Avg trades/bar     : {ohlcv_df['Trades'].mean():.1f} ticks")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    # Load tick data generated by tick_generator.py
    print("Loading tick data...")
    ticks = pd.read_csv("data/tick_data.csv", index_col="timestamp", parse_dates=True)
    print(f"Loaded {len(ticks):,} ticks\n")

    # Build bars at multiple frequencies
    frequencies = {
        "1s":   "1-second",
        "5s":   "5-second",
        "1min": "1-minute",
        "5min": "5-minute",
    }

    results = {}

    for freq, label in frequencies.items():
        bars = build_ohlcv_bars(ticks, frequency=freq)
        bars = compute_bar_returns(bars)
        results[freq] = bars
        print_ohlcv_summary(bars, frequency_label=label)

    # Save 1-minute bars (primary working dataset for next modules)
    output_path = "data/ohlcv_1min.csv"
    results["1min"].to_csv(output_path)
    print(f"Saved 1-minute OHLCV bars to {output_path}")

    # Show sample of what the data looks like
    print("\n--- Sample of 1-minute OHLCV bars (first 5) ---")
    display_cols = ["Open", "High", "Low", "Close", "Volume", "VWAP", "OFI", "Return"]
    print(results["1min"][display_cols].head().to_string())

    print("\n--- Bars with strongest buying pressure (OFI > 0.4) ---")
    strong_buy = results["1min"][results["1min"]["OFI"] > 0.4]
    print(f"Found {len(strong_buy)} such bars")
    print(strong_buy[display_cols].head().to_string())