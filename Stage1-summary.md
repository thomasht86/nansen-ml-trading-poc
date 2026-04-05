# Stage 1 Summary: Technical-Only Baseline

**Date:** 2026-04-05
**Objective:** Build end-to-end crypto trading pipeline using Nansen API + ML, establish a baseline with technical features only before adding on-chain signals in Stage 2.

---

## Architecture

```
CoinGecko OHLCV (4h, 90d) → 118 Technical Features → Triple Barrier Labels
    → LightGBM (3-class: buy/sell/hold) → Out-of-Sample Backtest → Paper Trading
```

**Pipeline modules:**

| Module | File | Purpose |
|---|---|---|
| API Client | `src/nsn/client.py` | Nansen REST API with retry/rate-limit |
| Data Collection | `src/nsn/collector.py` | 4-checkpoint collection pipeline |
| Public Data | `src/nsn/public_data.py` | CoinGecko fallback for OHLCV |
| Features | `src/nsn/features.py` | 86 ta-lib indicators + 32 custom features |
| Validation | `src/nsn/validation.py` | Pydantic models + sanity checks |
| Model | `src/nsn/model.py` | LightGBM with temporal train/test split |
| Backtest | `src/nsn/backtest.py` | Position-level sim with slippage/fees |
| Execution | `src/nsn/execution.py` | Signal generation + paper trading |
| Pipeline | `src/nsn/pipeline.py` | Full orchestrator with Rich CLI |

## Data

- **Source:** CoinGecko free API (Nansen credits exhausted during initial testing)
- **Universe:** 10 tokens across Solana + Base (BTC, ETH, SOL, UNI, AAVE, LINK, RENDER, JUP, BONK, WIF)
- **Period:** 2026-01-05 → 2026-04-05 (90 days)
- **Granularity:** 4-hour candles
- **Total candles:** 5,410 (541 per token)

## Labelling: Triple Barrier Method

Based on Marcos Lopez de Prado's *Advances in Financial Machine Learning*. Three barriers form a box around each entry:

| Barrier | Threshold | Hit Count | % |
|---|---|---|---|
| Take-profit (upper) | +4% | 926 | 17.1% |
| Stop-loss (lower) | -3% | 1,773 | 32.8% |
| Max hold (vertical, 6 candles = 24h) | ±1% dead zone | 2,701 | 50.0% |

**Label distribution:** sell (-1): 47.5% / buy (+1): 31.0% / hold (0): 21.6%

The bearish period means stop-losses are hit ~2x as often as take-profits — the labels honestly reflect the market regime.

## Features: 118 Technical Indicators

All computed via `ta.add_all_ta_features()` plus custom derived features.

**Categories:**
- **Trend (27):** MACD, ADX, Aroon, Ichimoku, KST, PSAR, SMA/EMA crossovers, STC, Trix, Vortex, Mass Index
- **Momentum (15):** RSI, Stochastic, Stochastic RSI, TSI, Ultimate Oscillator, Williams %R, PPO, PVO, ROC, KAMA
- **Volatility (21):** Bollinger Bands, Keltner Channel, Donchian Channel, ATR, Ulcer Index, multi-window rolling vol
- **Volume (13):** OBV, CMF, MFI, Force Index, EMV, VWAP, NVI, VPT, Accumulation/Distribution, volume ratios
- **Custom (42):** Multi-timeframe returns (1-24 candles), rolling volatility (6-48), volume ratios (6-24), price vs SMAs, candle body/wick features, higher-high/lower-low regime, z-scores

**Top 10 features by LightGBM gain importance:**

| Rank | Feature | Importance |
|---|---|---|
| 1 | trend_mass_index | 2,508 |
| 2 | others_cr (cumulative return) | 2,246 |
| 3 | trend_kst_diff | 2,222 |
| 4 | trend_aroon_ind | 1,963 |
| 5 | volatility_12 (12-candle vol) | 1,877 |
| 6 | momentum_pvo_hist | 1,817 |
| 7 | momentum_pvo_signal | 1,522 |
| 8 | volume_cmf (Chaikin Money Flow) | 1,372 |
| 9 | trend_adx | 1,339 |
| 10 | volatility_6 (6-candle vol) | 1,335 |

111 of 118 features had non-zero importance — LightGBM used nearly all of them.

## Model: LightGBM

- **Type:** Multi-class classifier (sell / hold / buy)
- **CV:** 5-fold TimeSeriesSplit on training data
- **Train/Test split:** 70% / 30% temporal (train → 2026-03-08, test 2026-03-09 →)

**Hyperparameters:**

```python
learning_rate   = 0.05
num_leaves      = 31
max_depth       = 6
min_child_samples = 20
subsample       = 0.8
colsample_bytree = 0.8
reg_alpha       = 0.1
reg_lambda      = 0.1
```

## Results

### Model Quality

| Metric | Train (CV) | Test (OOS) |
|---|---|---|
| **Accuracy** | 60.9% | **45.0%** |
| **Overfit gap** | — | **15.9%** |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Buy | 0.43 | 0.43 | **0.43** |
| Sell | 0.46 | 0.71 | **0.56** |
| Hold | 0.49 | 0.09 | 0.15 |

The model is significantly better than random (45% vs 33% on 3 classes). Sell detection is the strongest signal (F1=0.56). Hold recall is poor — the model rarely predicts hold, preferring to take a directional stance.

### Out-of-Sample Backtest

| Metric | In-Sample | Out-of-Sample | Buy & Hold (OOS) |
|---|---|---|---|
| **Total Return** | +197.5% | **-20.8%** | -1.8% |
| **Sharpe Ratio** | 13.99 | **-7.31** | — |
| **Max Drawdown** | 3.0% | **24.2%** | — |
| **Win Rate** | 80.7% | **29.1%** | — |
| **Total Trades** | 181 | **79** | — |
| **Avg Hold** | 20.4h | **22.3h** | — |

### Sanity Checks

| Check | Result | Notes |
|---|---|---|
| OOS > random | **PASS** | 45.0% > 33% baseline |
| Sufficient trades | **PASS** | 79 trades in test period |
| Overfitting | **FAIL** | 15.9% gap (>10% threshold) |
| Beats Buy & Hold | **FAIL** | -20.8% vs -1.8% |
| Sharpe realistic | **FAIL** | Negative Sharpe |

## Iterative Improvement Log

| Step | Features | CV Acc | OOS Acc | Gap | Buy F1 |
|---|---|---|---|---|---|
| Naive forward-return labels | 25 | 49.9% | 43.5% | 6.4% | 0.26 |
| + Triple Barrier labelling | 25 | 53.5% | 43.6% | 9.8% | 0.38 |
| + 118 features (ta.add_all) | 118 | 60.9% | **45.0%** | 15.9% | **0.43** |

Triple Barrier improved buy signal quality substantially (F1 0.26 → 0.38). Adding features improved OOS accuracy and balanced buy precision/recall (0.43/0.43).

## Key Observations

1. **Technicals alone can't predict short-term crypto.** The model learns patterns that don't generalize across market regimes. The training period was trending down, and the test period continued down but with different dynamics.

2. **The model is a better seller than buyer.** Sell F1=0.56 vs Buy F1=0.43. This makes intuitive sense — downside protection signals (high volatility, negative momentum) are more reliable than upside predictions.

3. **The overfit gap (15.9%) is the core problem.** The model has more capacity than the signal supports. This isn't solvable with regularization — we tried aggressive tuning and OOS got worse. The fix is more signal (on-chain features), not less model.

4. **Market regime matters.** The test period (March 2026) was broadly bearish for crypto. A strategy that buys in a bear market will lose. On-chain signals (smart money accumulation) could help identify when the regime shifts.

## Stage 2: Nansen On-Chain Features (Completed)

**Credits used:** ~86 of 1,000 (914 remaining)

### Data Collected

| Endpoint | Credits | Tokens covered | Features |
|---|---|---|---|
| SM Netflows | 15 | 5 of 10 (SOL, JUP, RENDER, AAVE, LINK) | 5 (net_flow 1h/24h/7d/30d + trader_count) |
| Flow Intelligence | 10 | 10 of 10 | 18 (6 segments x 3: net_flow, avg_flow, wallet_count) |
| Indicators | 100 | 5 of 10 (Solana tokens only) | 10 percentile + 10 ordinal score |

**Coverage gap:** Ethereum/Base tokens (BTC, ETH, UNI) returned empty indicator data from Nansen. Native tokens (SOL, ETH) excluded from SM netflows by default. Solana tokens (SOL, JUP, RENDER, BONK, WIF) had the richest on-chain signal.

### Results With On-Chain Features

| Metric | Stage 1 (technicals only) | Stage 2 (+ on-chain) | Delta |
|---|---|---|---|
| Total features | 118 | **161** (+33 on-chain) | +36% |
| CV Accuracy | 60.9% | 60.3% | -0.6% |
| **OOS Accuracy** | **45.0%** | **43.5%** | **-1.5%** |
| Overfit Gap | 15.9% | 16.8% | +0.9% |
| Buy F1 | 0.43 | 0.42 | -0.01 |
| Sell F1 | 0.56 | 0.55 | -0.01 |

### Why On-Chain Features Didn't Help

The on-chain data is a **point-in-time snapshot**, not a time series. Every candle for the same token receives identical SM netflow / flow intel / indicator values. LightGBM treats these as static token identifiers rather than predictive signals.

For on-chain features to add alpha, they need **temporal variation** — e.g., "SM netflow was +$500K yesterday but is -$200K today." This requires:

1. **Historical polling:** Collect SM netflows / flow intel daily over weeks to build a time series
2. **Delta features:** Compute change-over-time (e.g., netflow_24h - netflow_7d, or netflow today vs 7-day average)
3. **Event detection:** Flag when SM netflow crosses from negative to positive (accumulation signal)

### Key Insight

The Nansen API provides **current state** snapshots, not historical series. For a backtesting pipeline, you'd need to have been polling the API over the backtest period to have time-varying on-chain features. This is the fundamental limitation of retrospective analysis with snapshot-based APIs.

### Stage 2 Recommendations

1. **Build a data collector cron job** — poll SM netflows + flow intelligence daily, accumulate a time series in Parquet
2. **After 2-4 weeks of collection**, retrain with temporal on-chain features (netflow deltas, moving averages of whale flows, indicator score changes)
3. **Use the Nansen Agent endpoint** ($0.01/call) for natural language research queries to identify which tokens have the strongest SM signal before committing to detailed data collection
4. **Focus on Solana tokens** — Nansen coverage is deepest there (5/5 tokens had indicator data vs 0/5 for Ethereum)

---

*Run: `uv run nsn-trade --skip-collection --train-ratio 0.7`*
*Full logs: `nsn_pipeline.log`*
*Credits remaining: ~914 of 1,000*
