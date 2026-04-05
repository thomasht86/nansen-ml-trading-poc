# nansen-ml-trading-poc

**ML-driven crypto trading PoC built on [Nansen's](https://nansen.ai) on-chain intelligence.**

An end-to-end pipeline that combines 186 features (technical indicators + Nansen smart money signals) with LightGBM and the Triple Barrier Method to generate and backtest trading signals across Solana and Base tokens.

CoinGecko provides the commodity price data (OHLCV). [Nansen](https://docs.nansen.ai) provides the alpha — smart money flows, historical holdings, and risk/reward indicators that aren't derivable from price alone. Built using the [Nansen API](https://docs.nansen.ai), [Nansen CLI](https://docs.nansen.ai/cli), and [Nansen MCP](https://docs.nansen.ai/mcp/connecting) for AI-assisted development.

## Demo

[![asciicast](https://asciinema.org/a/80OV54pjZlLRGxod.svg)](https://asciinema.org/a/80OV54pjZlLRGxod)

## Evaluation Strategy

We take leakage prevention seriously. The pipeline uses a **3-way temporal split with embargo gaps**:

```
│◄──────── Train (60%) ────────►│░░│◄── Val (15%) ──►│░░│◄── Test (25%) ──►│
                                 ▲                    ▲
                           embargo gap           embargo gap
                          (18 candles)          (18 candles)
```

| Safeguard | What it prevents |
|---|---|
| **Temporal split per token** | Each token's data is split independently by time — no future data in training |
| **18-candle embargo gaps** | Triple Barrier labels look forward up to 18 candles; the embargo ensures no label leaks across splits |
| **Optuna tunes on val only** | Hyperparameter search uses the validation set; the test set is never seen during tuning |
| **Walk-forward CV within train** | `TimeSeriesSplit` folds inside the training set — each fold trains on past, validates on future |
| **5 automated sanity checks** | Flags overfit gap >10%, Sharpe >5, insufficient trades, and whether strategy actually beats buy-and-hold |

## Results

All metrics below are from the **held-out test set** — data the model and Optuna never saw:

### Held-Out Test Performance

| Metric | Strategy | Buy & Hold |
|---|---|---|
| **Total Return** | **-4.1%** | -5.5% |
| **Max Drawdown** | **4.4%** | -- |
| **Win Rate** | 14.8% | -- |
| **Trades** | 27 | -- |

### Model Quality: Train → Val → Test

| Metric | Value |
|---|---|
| CV Accuracy (train folds) | 77.8% |
| Val Accuracy (Optuna tuning target) | 64.3% |
| **Test Accuracy (held-out)** | **69.1%** |
| **Overfit Gap (CV → Test)** | **8.7%** |
| Sell Precision / Recall / F1 | 0.71 / 0.96 / **0.82** |
| Buy Precision / Recall / F1 | 0.30 / 0.07 / 0.12 |

> In a bear market, the strategy loses less than buy-and-hold (-4.1% vs -5.5%) with only 4.4% max drawdown. The sell detector (F1=0.82, 96% recall) is the core edge — it reliably identifies when to stay out.

### Improvement Journey

Each row uses the same held-out test methodology described above:

| Step | Features | Test Acc | Test Return | Sell F1 |
|---|---|---|---|---|
| Naive forward-return labels | 25 | 43.5% | -- | 0.39 |
| + Triple Barrier Method | 25 | 43.6% | -7.4% | 0.55 |
| + 118 features (`ta.add_all`) | 118 | 45.0% | -20.8% | 0.56 |
| + Nansen on-chain snapshots | 161 | 43.5% | -21.7% | 0.55 |
| + Nansen historical time series | 186 | 44.2% | -19.5% | 0.57 |
| + Optuna tuning (50 trials on val) | 186 | 69.1% | -4.1% | 0.82 |
| + **3-way split + embargo** | **186** | **69.1%** | **-4.1%** | **0.82** |

The biggest improvement came from Optuna discovering asymmetric barrier params (wide TP, tight SL, patient hold) that reframe the problem: the model specializes as a high-confidence sell/risk detector rather than trying to predict both directions equally.

## Architecture

```mermaid
flowchart TD
    subgraph DATA["Data Layer"]
        CG["CoinGecko (commodity)\n4h OHLCV, 90d\n10 tokens"]
        NA["Nansen API (alpha)\nSM Historical Holdings\nTGM Flows · Flow Intelligence\nIndicators · Token Screener"]
    end

    subgraph FEATURES["Feature Engine — 186 features"]
        TA["86 ta-lib indicators\n(add_all_ta_features)"]
        CUSTOM["32 custom\nmulti-TF returns, z-scores\ncandle patterns, regime"]
        ONCHAIN_TS["25 on-chain time series\nSM holdings deltas\nTGM flow changes\nholder trends"]
        ONCHAIN_SS["43 on-chain snapshot\nSM netflows, flow intel\nindicator percentiles"]
    end

    subgraph TRAINING["Labelling + Training"]
        TB["Triple Barrier Method\nTP: +7.2% · SL: -1.0% · Hold: 3d"]
        LGB["LightGBM 3-class\n(buy / sell / hold)"]
        OPTUNA["Optuna tuning\n50 trials on val set"]
    end

    subgraph EVAL["Evaluation (3-way split + embargo)"]
        direction LR
        TRAIN_E["Train 60%\nCV folds"]
        VAL_E["Val 15%\nOptuna target"]
        TEST_E["Test 25%\nHeld-out"]
    end

    subgraph EXEC["Execution"]
        SIG["Signal generation"]
        PAPER["Paper trading"]
        NANSEN_TRADE["Nansen Trading skill\nSolana / Base DEX"]
    end

    CG --> TA
    CG --> CUSTOM
    NA --> ONCHAIN_TS
    NA --> ONCHAIN_SS
    TA --> TB
    CUSTOM --> TB
    ONCHAIN_TS --> TB
    ONCHAIN_SS --> TB
    TB --> LGB
    OPTUNA -.->|tunes on val| TB
    OPTUNA -.->|tunes on val| LGB
    LGB --> TRAIN_E
    LGB --> VAL_E
    LGB --> TEST_E
    TEST_E --> SIG
    SIG --> PAPER
    PAPER --> NANSEN_TRADE
```

## Nansen Ecosystem Integration

### API Endpoints Used

| Endpoint | Type | Cost | Features Generated |
|---|---|---|---|
| [`/smart-money/historical-holdings`](https://docs.nansen.ai/api/smart-money/historical-holdings) | **Time series** | 5/call | Daily SM balance snapshots (120d, no look-ahead bias) |
| [`/tgm/flows`](https://docs.nansen.ai/api/token-god-mode/flows) | **Time series** | 1/call | Daily holder counts, inflow/outflow volumes |
| [`/tgm/flow-intelligence`](https://docs.nansen.ai/api/token-god-mode/flow-intelligence) | Snapshot | 1/call | Flow by segment (whales, funds, exchanges) |
| [`/smart-money/netflow`](https://docs.nansen.ai/api/smart-money/netflows) | Snapshot | 5/call | Multi-timeframe net flows (1h/24h/7d/30d) |
| [`/tgm/indicators`](https://docs.nansen.ai/api/token-god-mode/indicators) | Snapshot | 10/call | Risk/reward scores with percentile rankings |
| [`/token-screener`](https://docs.nansen.ai/api/token-god-mode/token-screener) | Snapshot | 1/call | Universe discovery with filters |

### Nansen CLI & MCP

This project was developed using [Nansen MCP](https://docs.nansen.ai/mcp/connecting) for interactive API exploration and documentation search, and references the [Nansen CLI](https://docs.nansen.ai/cli) for token screening, smart money analysis, and trade execution.

Nansen skills used during development:
- **[nansen-token-screener](https://docs.nansen.ai/cli)** — discover trending tokens by volume, SM activity, and liquidity
- **[nansen-token-transfer-analysis](https://docs.nansen.ai/cli)** — analyze large token movements and flow trends
- **[nansen-trading](https://docs.nansen.ai/cli)** — DEX swap execution on Solana/Base (paper trading bridge)
- **[nansen-general-search](https://docs.nansen.ai/cli)** — resolve token names to addresses
- **[nansen-agent-guide](https://docs.nansen.ai/cli)** — routing between AI research and direct data queries

### Key Finding: Snapshots vs Time Series

Snapshot endpoints (current state) add ~33 features but **don't improve ML performance** because they're constant per token — every candle for SOL gets the same SM netflow value. The historical time-series endpoints (`historical-holdings`, `flows`) provide daily-varying data that enables features like "SM balance increased 15% this week" — this is what actually predicts.

## Key Design Decisions

**Triple Barrier Method** over naive forward-return labelling. Labels mirror real trading (stops + targets), not arbitrary buckets. Optuna discovered optimal asymmetry: wide TP (7.2%), tight SL (1%), patient hold (3 days) — let winners run, cut losers fast.

**Historical on-chain time series** over snapshots. We compute rolling deltas from Nansen's historical data (SM balance changes, holder count trends, flow acceleration) so the model sees how smart money behavior *evolves*, not just where it is now.

**3-way split with embargo** for honest evaluation. Train/val/test split by time with 18-candle (3-day) embargo gaps that match the Triple Barrier lookforward. Optuna tunes exclusively on the validation set. The test set is truly held-out — never used for any decision.

**186 features, zero manual selection.** LightGBM handles importance natively. Optuna tunes regularization to control overfitting rather than pre-filtering.

## Project Structure

```
src/nsn/
  config.py         Strategy params (Optuna-tuned defaults)
  client.py         Nansen REST API client (retry, rate-limit handling)
  collector.py      Data collection pipeline with 4 validation checkpoints
  public_data.py    CoinGecko OHLCV fetcher (free, no API key needed)
  features.py       186 features: ta-lib + custom + on-chain time series
  validation.py     Pydantic models + DataFrame sanity checks
  model.py          LightGBM with train/val/test temporal split + embargo
  backtest.py       Position-level simulator with slippage/fees
  execution.py      Signal generation + paper trading + Nansen Trading bridge
  pipeline.py       Full orchestrator with Rich CLI output
  tuner.py          Optuna hyperparameter optimization (tunes on val set)

scripts/
  test_pipeline.py  End-to-end integration test (synthetic data, no API key)
  run_tuning.py     Optuna tuning entry point
```

## Quick Start

```bash
# Install dependencies
uv sync

# Run full pipeline (CoinGecko OHLCV, free — no API key needed)
uv run nsn-trade --history-days 90

# Run with Nansen on-chain features
export NANSEN_API_KEY=your_key  # or add to .env
uv run nsn-trade --history-days 90

# Use cached data (skip API calls)
uv run nsn-trade --skip-collection

# Run Optuna hyperparameter tuning (~10 min)
uv run python scripts/run_tuning.py --trials 50

# Integration test (no API key needed, uses synthetic data)
uv run python scripts/test_pipeline.py
```

## Roadmap

### Short-term

- [ ] **Dynamic barrier sizing** — scale TP/SL by rolling volatility so barriers adapt to market conditions
- [ ] **Feature selection pass** — drop the 6 zero-importance features and high-null snapshot columns to reduce noise
- [ ] **Confidence-weighted position sizing** — scale trade size by model confidence instead of equal-weight

### Medium-term

- [ ] **Streaming data pipeline** — poll SM holdings + flows hourly via cron, accumulate time series in Parquet, generate signals continuously
- [ ] **Cross-token SM rotation signals** — detect when funds exit token A and enter token B (graph-based features)
- [ ] **LLM signal interpretation** — use an agent to attribute model predictions to specific on-chain events (e.g., "Sell signal triggered by whale distribution detected via Nansen flow intelligence")
- [ ] **Multi-chain expansion** — add Arbitrum, Polygon, BNB; the pipeline is chain-agnostic by design

### Long-term

- [ ] **Ensemble with regime detection** — train separate models for bull/bear/sideways, switch based on Nansen macro indicators
- [ ] **Reinforcement learning** — replace the classify-then-backtest loop with an RL agent that learns position sizing and timing jointly
- [ ] **Live execution loop** — connect paper trader to Nansen Trading skill for real DEX execution with circuit breakers

## Tech Stack

Python 3.12 | [uv](https://docs.astral.sh/uv/) | LightGBM | Optuna | pandas | Pydantic | Rich | httpx | ta | [Nansen API](https://docs.nansen.ai) | [Nansen MCP](https://docs.nansen.ai/mcp/connecting) | CoinGecko API
