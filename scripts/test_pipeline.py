"""End-to-end test: run the full pipeline on synthetic data (no API key needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from rich.console import Console

from nsn.backtest import Backtester, run_buy_and_hold_baseline
from nsn.config import DEFAULT_CONFIG, StrategyConfig
from nsn.execution import PaperTrader, SignalGenerator
from nsn.features import build_feature_matrix
from nsn.model import SmartMoneyModel
from nsn.validation import check_ohlcv_sanity, check_features_sanity, check_labels_sanity

console = Console()
np.random.seed(42)


def generate_synthetic_ohlcv(
    n_tokens: int = 5,
    n_candles: int = 500,
) -> pd.DataFrame:
    """Generate realistic-looking OHLCV data for testing."""
    frames = []
    base_time = pd.Timestamp("2025-01-01")

    for i in range(n_tokens):
        addr = f"0x{'a' * 38}{i:02d}"
        symbol = f"TOKEN{i}"

        # Random walk price
        returns = np.random.normal(0.001, 0.03, n_candles)
        prices = 10 * np.exp(np.cumsum(returns))

        timestamps = pd.date_range(base_time, periods=n_candles, freq="4h")

        df = pd.DataFrame({
            "timestamp": timestamps,
            "open": prices * (1 + np.random.uniform(-0.01, 0.01, n_candles)),
            "high": prices * (1 + np.abs(np.random.normal(0, 0.02, n_candles))),
            "low": prices * (1 - np.abs(np.random.normal(0, 0.02, n_candles))),
            "close": prices,
            "volume": np.random.lognormal(15, 1, n_candles),
            "volume_usd": np.random.lognormal(10, 1, n_candles),
            "token_address": addr,
            "chain": "solana" if i % 2 == 0 else "base",
            "symbol": symbol,
        })
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def generate_synthetic_sm_netflows(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic SM netflow data."""
    tokens = ohlcv[["token_address", "chain", "symbol"]].drop_duplicates()
    tokens["net_flow_usd"] = np.random.normal(50_000, 200_000, len(tokens))
    tokens["trader_count"] = np.random.randint(5, 100, len(tokens))
    tokens["market_cap"] = np.random.lognormal(18, 2, len(tokens))
    return tokens


def generate_synthetic_flow_intel(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic flow intelligence data."""
    tokens = ohlcv["token_address"].unique()
    segments = ["Public Figures", "Whales", "Smart Traders", "Exchanges", "Fresh Wallets"]
    rows = []
    for addr in tokens:
        for seg in segments:
            rows.append({
                "token_address": addr,
                "chain": ohlcv[ohlcv["token_address"] == addr]["chain"].iloc[0],
                "segment": seg,
                "net_flow_usd": np.random.normal(10_000, 50_000),
                "avg_flow_usd": np.random.normal(5_000, 10_000),
                "wallet_count": np.random.randint(1, 50),
            })
    return pd.DataFrame(rows)


def generate_synthetic_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic Nansen indicators."""
    tokens = ohlcv["token_address"].unique()
    indicator_names = [
        "btc-reflexivity", "liquidity-risk", "concentration-risk",
        "price-momentum", "trading-range", "cex-flows",
    ]
    rows = []
    for addr in tokens:
        for name in indicator_names:
            cat = "risk" if "risk" in name or "reflexivity" in name else "reward"
            rows.append({
                "token_address": addr,
                "chain": ohlcv[ohlcv["token_address"] == addr]["chain"].iloc[0],
                "name": name,
                "category": cat,
                "score": np.random.choice(["low", "medium", "high"]),
                "signal": np.random.uniform(-1, 1),
                "signal_percentile": np.random.uniform(0, 100),
            })
    return pd.DataFrame(rows)


def main():
    console.rule("[bold magenta]NSN Pipeline Integration Test (Synthetic Data)")

    # --- Generate synthetic data ---
    console.print("\n[bold]Generating synthetic data...[/]")
    ohlcv = generate_synthetic_ohlcv(n_tokens=5, n_candles=500)
    sm_netflows = generate_synthetic_sm_netflows(ohlcv)
    flow_intel = generate_synthetic_flow_intel(ohlcv)
    indicators = generate_synthetic_indicators(ohlcv)

    console.print(f"  OHLCV: {ohlcv.shape}")
    console.print(f"  SM netflows: {sm_netflows.shape}")
    console.print(f"  Flow intel: {flow_intel.shape}")
    console.print(f"  Indicators: {indicators.shape}")

    # --- Checkpoint 1: Validate raw OHLCV ---
    console.rule("[cyan]Checkpoint 1: OHLCV Validation")
    for token in ohlcv["token_address"].unique():
        token_ohlcv = ohlcv[ohlcv["token_address"] == token]
        check_ohlcv_sanity(token_ohlcv, label=token[:12])
    console.print("[green]✓ OHLCV validation passed[/]")

    # --- Feature engineering ---
    console.rule("[cyan]Checkpoint 2: Feature Engineering")
    config = StrategyConfig(
        forward_return_hours=6,  # 6 x 4h candles = 24h
        buy_threshold=0.03,
        sell_threshold=-0.02,
    )
    features = build_feature_matrix(
        ohlcv=ohlcv,
        sm_netflows=sm_netflows,
        flow_intel=flow_intel,
        indicators=indicators,
        config=config,
    )

    # Validate features
    feature_cols = [
        c for c in features.columns
        if c not in ("timestamp", "token_address", "chain", "symbol", "label", "forward_return")
    ]
    report = check_features_sanity(features[feature_cols], label="synthetic_features")
    console.print(f"[green]✓ Features: {features.shape}, issues: {len(report['issues'])}[/]")

    # Validate labels
    labeled = features[features["label"].notna()]
    check_labels_sanity(labeled["label"], label="synthetic_labels")
    console.print(f"[green]✓ Labels: {labeled['label'].value_counts().to_dict()}[/]")

    # --- Model training ---
    console.rule("[cyan]Checkpoint 3: Model Training")
    model = SmartMoneyModel()
    train_results = model.train(features, n_splits=3)

    assert train_results["mean_accuracy"] > 0, "Model accuracy should be > 0"
    assert train_results["n_features"] > 10, "Should have >10 features"
    console.print(
        f"[green]✓ Model: {train_results['mean_accuracy']:.1%} accuracy, "
        f"{train_results['n_features']} features[/]"
    )

    # --- Predictions ---
    console.rule("[cyan]Checkpoint 4: Predictions")
    predictions = model.predict(features)
    pred_dist = predictions["pred_label"].value_counts().to_dict()
    console.print(f"  Prediction distribution: {pred_dist}")
    assert len(predictions) == len(features), "Should have same number of predictions as features"
    console.print(f"[green]✓ Predictions: {len(predictions)} rows[/]")

    # --- Backtesting ---
    console.rule("[cyan]Checkpoint 5: Backtesting")
    backtester = Backtester(config=config)
    bt_result = backtester.run(predictions, ohlcv)

    metrics = bt_result.metrics
    assert "total_trades" in metrics, "Should have total_trades metric"
    assert "sharpe_ratio" in metrics, "Should have sharpe_ratio metric"
    assert not bt_result.equity_curve.empty, "Equity curve should not be empty"
    console.print(f"[green]✓ Backtest: {metrics['total_trades']} trades, "
                  f"return={metrics.get('total_return_pct', 0):.1%}[/]")

    # Baseline
    baseline = run_buy_and_hold_baseline(ohlcv, config.initial_capital)

    # --- Signal generation ---
    console.rule("[cyan]Checkpoint 6: Signal Generation")
    sig_gen = SignalGenerator(config=config)
    signals = sig_gen.generate(predictions)
    console.print(f"[green]✓ Generated {len(signals)} signals[/]")

    # --- Paper trading ---
    console.rule("[cyan]Checkpoint 7: Paper Trading")
    paper = PaperTrader(config=config)
    actions = paper.execute_signals(signals)
    summary = paper.summary()
    console.print(f"[green]✓ Paper trades: {len(actions)} executed, "
                  f"cash=${summary['cash']:,.0f}[/]")

    # === FINAL REPORT ===
    console.rule("[bold green]ALL CHECKPOINTS PASSED")
    console.print(f"\n[bold]Pipeline components verified:[/]")
    console.print(f"  1. OHLCV validation      ✓")
    console.print(f"  2. Feature engineering    ✓  ({features.shape[1]} features)")
    console.print(f"  3. Model training         ✓  ({train_results['mean_accuracy']:.1%} acc)")
    console.print(f"  4. Predictions            ✓  ({len(predictions)} rows)")
    console.print(f"  5. Backtesting            ✓  ({metrics['total_trades']} trades)")
    console.print(f"  6. Signal generation      ✓  ({len(signals)} signals)")
    console.print(f"  7. Paper trading          ✓  ({len(actions)} executions)")
    console.print()
    console.print(f"[dim]Ready to run with real data: NANSEN_API_KEY=... uv run nsn-trade[/]")


if __name__ == "__main__":
    main()
