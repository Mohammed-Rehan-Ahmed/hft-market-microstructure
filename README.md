# High-Frequency Financial Market Microstructure Analysis

An end-to-end market microstructure analysis project that simulates **tick-by-tick trading data** and analyzes how markets behave at millisecond resolution. Covers the full pipeline -- synthetic data generation, OHLCV resampling, volatility regime detection, bid-ask spread analysis, order flow imbalance, and price impact measurement.

> Built as a portfolio project to demonstrate time-series data engineering, statistical analysis, and financial domain knowledge using only Python, NumPy, and Pandas.

---

## Key Results

| Metric | Value | Interpretation |
|---|---|---|
| Annualized realized volatility | 67.4% | High-stress trading day simulation |
| Volatile bars detected | 11 / 374 (2.7%) | Matches normal distribution prediction (3%) |
| High-volatility events flagged | 2 (both surges) | Z-score > 2.5 threshold |
| Avg bid-ask spread | Rs.4.34 (0.29%) | Realistic for a mid-cap NSE stock |
| OFI directional hit rate | 52.96% | Near-random at 1-min resolution (efficient market) |
| BLOCK trade price impact | 0.089 bps | 3.4x higher than SMALL trades |
| Impact during EXTREME regime | 1.75 bps | **35x more expensive than calm periods** |

---

## What This Project Does

### Phase 1 -- Data Generation and OHLCV Resampling
- Simulates 50,000 ticks across a full NSE trading session (9:15 AM - 3:30 PM IST)
- Uses **Geometric Brownian Motion** with a causal price impact term -- large trades move prices
- Constructs OHLCV bars at 4 frequencies: 1-second, 5-second, 1-minute, 5-minute
- Computes VWAP (Volume-Weighted Average Price) and Order Flow Imbalance per bar

### Phase 2 -- Volatility Engine
- Rolling realized volatility using NumPy (20-bar and 5-bar windows)
- Exponentially Weighted Moving volatility (reacts faster to sudden moves)
- Z-score normalization of returns to detect statistically unusual price moves
- Volatility regime classification: CALM / NORMAL / VOLATILE / EXTREME
- Automatic event detection using return Z-score threshold (> 2.5 sigma)

### Phase 3 -- Bid-Ask Spread and Order Flow Imbalance
- Tick-level spread analysis (bypasses aggregation bias of 1-minute bars)
- Spread comparison between volatile and calm regimes at tick resolution
- Minute-level OFI: measures buying vs selling pressure per bar
- OFI predictive power test: does current order flow predict next bar's direction?
- Event study: spread behavior in the 5 minutes before and after each flagged event

### Phase 4 -- Price Impact Analysis
- Trade size classification into SMALL / MEDIUM / LARGE / BLOCK buckets (percentile-based)
- Immediate price impact per size bucket: how many basis points does each trade move the market?
- Temporary vs permanent impact decomposition across time horizons (t+5 to t+100 ticks)
- Regime-conditional impact: cost of executing large trades during calm vs stressed markets
- Square root law verification: does impact scale as sqrt(volume)?

---

## Dataset

Synthetic tick data generated with a realistic market model:

| Property | Value |
|---|---|
| Total ticks | 50,000 |
| Trading session | 9:15 AM - 3:28 PM IST (single day) |
| Starting price | Rs.1,500 (NSE mid-cap style) |
| Annual volatility | 25% (GBM parameter) |
| Annual drift | 8% |
| Price impact model | Linear: log_return += lambda * signed_volume_norm |
| Avg bid-ask spread | Rs.4.34 |
| Total volume | ~50 million shares |
| Buy / Sell split | ~50% / 50% |

Price follows **Geometric Brownian Motion** with an added impact term: large buy orders push price up and large sell orders push it down, creating a realistic causal structure between trade flow and price movement.

---

## Key Findings

- **Volatile periods are rare but severe** -- only 2.7% of bars are VOLATILE/EXTREME, but realized volatility peaks at 89% annualized during those windows
- **OFI has no predictive power at 1-minute resolution** -- hit rate of 52.96% is statistically near-random, consistent with the Efficient Market Hypothesis at this timescale
- **BLOCK trades leave a permanent footprint** -- impact stays at 0.10 bps at t+100 ticks, confirming informed trading. SMALL trade impact decays to near-zero, confirming noise trading
- **Regime amplifies impact dramatically** -- EXTREME regime large-trade impact (1.75 bps) is 35x higher than CALM (0.05 bps), meaning market stress makes large execution very costly
- **Spread widens after events, not before** -- event study shows spread at Rs.4.58 at the event minute, declining to Rs.4.22 by t+5, consistent with post-shock stabilization

---

## Known Limitations

These are honest limitations, not bugs:

- **No U-shaped intraday spread pattern** -- real markets show widest spreads at open/close due to trader behavior. Our spread is driven purely by local volatility, which stays flat across the day
- **Weak spread-volatility correlation at 1-minute level** -- caused by aggregation bias: 133 ticks averaged into one bar smooths out the tick-level relationship. The relationship exists at tick resolution
- **Square root law only approximate** -- observed impact ratio is 3.4x (BLOCK vs SMALL) vs the 8.5x predicted by the theoretical square root law, because our impact model is linear, not concave

---

## Project Structure

```
hft_project/
|-- data/
|   |-- tick_data.csv                   <- 50,000 raw ticks (generated)
|   |-- ohlcv_1min.csv                  <- 374 one-minute OHLCV bars
|   |-- ohlcv_with_volatility.csv       <- OHLCV + Z-scores + regimes + events
|   |-- spread_ofi_results.csv          <- Spread and OFI enriched dataset
|   `-- price_impact_results.csv        <- Per-tick impact measurements
|-- tick_generator.py                   <- Phase 1a: GBM tick data simulation
|-- ohlcv_resampler.py                  <- Phase 1b: OHLCV bar construction + VWAP
|-- volatility_engine.py                <- Phase 2: Rolling vol, Z-scores, regimes
|-- spread_ofi_analysis.py              <- Phase 3: Spread and order flow analysis
|-- price_impact.py                     <- Phase 4: Price impact measurement
`-- README.md
```

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/<your-username>/hft-microstructure-analysis.git
cd hft-microstructure-analysis
```

**2. Install dependencies**
```bash
pip install numpy pandas
```
No other libraries required.

**3. Run scripts in order**
```bash
python tick_generator.py         # generates data/tick_data.csv
python ohlcv_resampler.py        # generates data/ohlcv_1min.csv
python volatility_engine.py      # generates data/ohlcv_with_volatility.csv
python spread_ofi_analysis.py    # generates data/spread_ofi_results.csv
python price_impact.py           # generates data/price_impact_results.csv
```

**Total runtime:** under 60 seconds end to end

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| NumPy | GBM simulation, rolling volatility, Z-scores, price impact |
| Pandas | Tick data management, resample(), groupby(), time-series indexing |

---

## Concepts Demonstrated

| Concept | Where Used | Why It Matters |
|---|---|---|
| Geometric Brownian Motion | tick_generator.py | Industry-standard price model |
| OHLCV resampling | ohlcv_resampler.py | Universal format for financial data |
| VWAP | ohlcv_resampler.py | Institutional execution benchmark |
| Rolling volatility | volatility_engine.py | Core risk measurement |
| Z-score anomaly detection | volatility_engine.py | Statistical event detection |
| Volatility regimes | volatility_engine.py | Market state classification |
| Bid-ask spread | spread_ofi_analysis.py | Direct measure of market liquidity |
| Order Flow Imbalance | spread_ofi_analysis.py | Leading indicator of price direction |
| Event study methodology | spread_ofi_analysis.py | Standard in finance research |
| Price impact | price_impact.py | Execution cost for large trades |
| Temp vs permanent impact | price_impact.py | Informed vs noise trader distinction |
| Square root law | price_impact.py | Foundational market impact model |