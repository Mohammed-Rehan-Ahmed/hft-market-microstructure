"""
tick_generator.py
-----------------
Generates realistic synthetic tick-by-tick market data using
Geometric Brownian Motion (GBM) with a price impact component.
 
What is GBM?
    Price tomorrow = Price today * exp(drift + volatility * random_shock)
    This ensures prices are always positive and move randomly,
    just like real stocks.
 
What is Price Impact?
    In real markets, large trades CAUSE price to move.
    A large buy order pushes price up.
    A large sell order pushes price down.
    This is modeled as an additional term in the log return formula:
 
        log_return = GBM_component + impact_lambda * signed_volume_norm
 
    Where:
        impact_lambda       = how sensitive price is to order flow
        signed_volume_norm  = +1 for max buy, -1 for max sell, 0 for neutral
 
    This causal structure is what makes Phase 4 (price impact analysis)
    produce realistic results.
 
Outputs a CSV with columns:
    timestamp   - millisecond-precision datetime
    price       - mid price of the stock
    bid         - best buy price  (price - half spread)
    ask         - best sell price (price + half spread)
    spread      - bid-ask spread
    volume      - number of shares in this trade
    side        - 'buy' or 'sell' (direction of the trade)
    log_return  - log return of this tick
"""
 
import numpy as np
import pandas as pd
 
 
def generate_tick_data(
    n_ticks=50000,
    start_price=1500.0,
    annual_volatility=0.25,
    annual_drift=0.08,
    base_spread=0.50,
    impact_lambda=0.0004,
    seed=42
):
    """
    Generate synthetic tick-by-tick market data with realistic price impact.
 
    Parameters
    ----------
    n_ticks           : total number of ticks to generate
    start_price       : opening price (e.g. 1500.0 for a Nifty stock)
    annual_volatility : yearly volatility (0.25 = 25%, typical for mid-cap)
    annual_drift      : yearly price trend (0.08 = 8% annual return)
    base_spread       : minimum bid-ask spread in price units
    impact_lambda     : price impact coefficient (higher = more impact per trade)
    seed              : random seed for reproducibility
 
    Returns
    -------
    pd.DataFrame with columns: timestamp, price, bid, ask, spread,
                                volume, side, log_return
    """
    np.random.seed(seed)
 
    # ----------------------------------------------------------------
    # 1. SIMULATE TIMESTAMPS
    #    Trading day: 9:15 AM to 3:30 PM IST = 375 minutes
    # ----------------------------------------------------------------
    trading_seconds = 375 * 60  # 22,500 seconds
 
    intervals_ms = np.random.exponential(
        scale=(trading_seconds * 1000) / n_ticks,
        size=n_ticks
    ).astype(int)
    intervals_ms = np.clip(intervals_ms, 1, 5000)
 
    cumulative_ms = np.cumsum(intervals_ms)
    mask = cumulative_ms <= (trading_seconds * 1000)
    cumulative_ms = cumulative_ms[mask]
    actual_ticks = len(cumulative_ms)
 
    market_open = pd.Timestamp("2024-01-15 09:15:00")
    timestamps = market_open + pd.to_timedelta(cumulative_ms, unit="ms")
 
    # ----------------------------------------------------------------
    # 2. SIMULATE VOLUME FIRST
    #    Volume must be generated before price because in real markets
    #    trade volume causally influences price movement.
    #    Large trades push price more than small trades.
    # ----------------------------------------------------------------
    volume = np.random.lognormal(mean=5.5, sigma=1.2, size=actual_ticks)
    volume = np.clip(volume, 1, 100000).astype(int)
 
    # ----------------------------------------------------------------
    # 3. SIMULATE TRADE DIRECTION
    #    Generated before price for the same causal reason.
    #    buy  = +1 (pushes price up)
    #    sell = -1 (pushes price down)
    # ----------------------------------------------------------------
    raw_direction = np.random.uniform(0, 1, actual_ticks)
    # Slight momentum: will be refined after returns are known
    side_numeric = np.where(raw_direction < 0.5, 1, -1)  # +1 buy, -1 sell
 
    # ----------------------------------------------------------------
    # 4. COMPUTE SIGNED VOLUME (normalized)
    #    signed_volume = direction * volume
    #    Normalized to [-1, +1] using 95th percentile as reference.
    #    This prevents extreme outlier trades from dominating impact.
    # ----------------------------------------------------------------
    signed_volume = side_numeric * volume.astype(float)
 
    # Use 95th percentile of absolute volume as normalization factor
    vol_95th = np.percentile(np.abs(signed_volume), 95)
    signed_volume_norm = np.clip(signed_volume / vol_95th, -1.0, 1.0)
 
    # ----------------------------------------------------------------
    # 5. SIMULATE PRICES WITH PRICE IMPACT
    #    log_return = GBM_component + impact_component
    #
    #    GBM component:
    #        (drift - 0.5*vol^2)*dt + vol*sqrt(dt)*Z
    #        This is the standard random walk in continuous time
    #
    #    Impact component:
    #        impact_lambda * signed_volume_norm
    #        A large buy (signed_vol_norm ~ +1) adds impact_lambda to return
    #        A large sell (signed_vol_norm ~ -1) subtracts impact_lambda
    #        This creates the causal link: large trades move prices
    # ----------------------------------------------------------------
    dt = 1 / (252 * 22500)
 
    random_shocks = np.random.standard_normal(actual_ticks)
 
    gbm_component    = ((annual_drift - 0.5 * annual_volatility**2) * dt
                        + annual_volatility * np.sqrt(dt) * random_shocks)
 
    impact_component = impact_lambda * signed_volume_norm
 
    log_returns = gbm_component + impact_component
 
    # Price path
    price_multipliers = np.exp(log_returns)
    price_multipliers[0] = 1.0
    prices = start_price * np.cumprod(price_multipliers)
 
    # ----------------------------------------------------------------
    # 6. REFINE TRADE DIRECTION USING ACTUAL RETURNS
    #    Now that we have returns, we add momentum bias:
    #    More buyers when price is rising, more sellers when falling.
    #    This is realistic -- traders react to price moves.
    # ----------------------------------------------------------------
    buy_probability = 0.5 + 0.2 * np.sign(log_returns)
    random_uniform  = np.random.uniform(0, 1, actual_ticks)
    side_final      = np.where(random_uniform < buy_probability, "buy", "sell")
 
    # ----------------------------------------------------------------
    # 7. SIMULATE BID-ASK SPREAD
    #    Spread reacts to local volatility (window=5 for fast reaction)
    # ----------------------------------------------------------------
    abs_returns = np.abs(log_returns)
 
    roll_window = 5
    kernel = np.ones(roll_window) / roll_window
    rolling_vol = np.convolve(abs_returns, kernel, mode="same")
 
    vol_adjustment = rolling_vol * start_price * 20
    spread = base_spread + vol_adjustment
    spread = np.clip(spread, base_spread, base_spread * 12)
 
    half_spread = spread / 2
    bid = prices - half_spread
    ask = prices + half_spread
 
    # ----------------------------------------------------------------
    # 8. VOLUME BOOST: large price moves attract more volume
    # ----------------------------------------------------------------
    volume_boost = 1 + 3 * abs_returns / abs_returns.max()
    volume = (volume * volume_boost).astype(int)
    volume = np.clip(volume, 1, 100000)
 
    # ----------------------------------------------------------------
    # 9. ASSEMBLE INTO DATAFRAME
    # ----------------------------------------------------------------
    df = pd.DataFrame({
        "timestamp":  timestamps,
        "price":      np.round(prices, 2),
        "bid":        np.round(bid, 2),
        "ask":        np.round(ask, 2),
        "spread":     np.round(spread, 4),
        "volume":     volume,
        "side":       side_final,
        "log_return": np.round(log_returns, 8)
    })
 
    df = df.set_index("timestamp")
    return df
 
 
def save_tick_data(df, filepath="data/tick_data.csv"):
    """Save tick data to CSV for use in other modules."""
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath)
    print(f"Saved {len(df):,} ticks to {filepath}")
 
 
if __name__ == "__main__":
    print("Generating tick data...")
    ticks = generate_tick_data(n_ticks=50000)
 
    print("\n--- First 5 rows ---")
    print(ticks.head())
 
    print("\n--- Last 5 rows ---")
    print(ticks.tail())
 
    print("\n--- Basic stats ---")
    print(f"Total ticks generated : {len(ticks):,}")
    print(f"Time range            : {ticks.index[0]} -> {ticks.index[-1]}")
    print(f"Opening price         : Rs.{ticks['price'].iloc[0]:.2f}")
    print(f"Closing price         : Rs.{ticks['price'].iloc[-1]:.2f}")
    print(f"Price range           : Rs.{ticks['price'].min():.2f} - Rs.{ticks['price'].max():.2f}")
    print(f"Avg bid-ask spread    : Rs.{ticks['spread'].mean():.4f}")
    print(f"Total volume traded   : {ticks['volume'].sum():,} shares")
    print(f"Buy trades            : {(ticks['side']=='buy').sum():,}")
    print(f"Sell trades           : {(ticks['side']=='sell').sum():,}")
 
    # Verify price impact is working
    # Buy trades should have positive average log return
    # Sell trades should have negative average log return
    buy_avg_return  = ticks[ticks["side"] == "buy"]["log_return"].mean()
    sell_avg_return = ticks[ticks["side"] == "sell"]["log_return"].mean()
    print(f"\n--- Price impact verification ---")
    print(f"Avg log return on BUY  trades : {buy_avg_return:.8f} (should be positive)")
    print(f"Avg log return on SELL trades : {sell_avg_return:.8f} (should be negative)")
    direction_ok = buy_avg_return > 0 and sell_avg_return < 0
    print(f"Price impact causal link      : {'OK' if direction_ok else 'CHECK LAMBDA'}")
 
    save_tick_data(ticks, filepath="data/tick_data.csv")
 