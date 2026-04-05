"""Main pipeline orchestrator: collect → features → model → backtest → signal."""

from __future__ import annotations

import sys

import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table

from nsn.backtest import Backtester, run_buy_and_hold_baseline
from nsn.client import NansenClient, NansenAPIError
from nsn.collector import DataCollector
from nsn.config import DEFAULT_CONFIG, PROCESSED_DIR, RAW_DIR, StrategyConfig
from nsn.execution import PaperTrader, SignalGenerator
from nsn.features import build_feature_matrix
from nsn.model import SmartMoneyModel, temporal_train_val_test_split
from nsn.public_data import fetch_coingecko_ohlcv

console = Console()

# Configure loguru
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
)
logger.add(
    "nsn_pipeline.log",
    rotation="10 MB",
    level="DEBUG",
)


def run_pipeline(
    config: StrategyConfig | None = None,
    skip_collection: bool = False,
    train_ratio: float = 0.6,
    val_ratio: float = 0.15,
) -> dict:
    """Execute the full trading pipeline with train/val/test evaluation.

    Args:
        config: Strategy configuration. Uses defaults if None.
        skip_collection: If True, load data from disk instead of API.
        train_ratio: Fraction for training (default 0.6).
        val_ratio: Fraction for validation (default 0.15). Remainder is test.

    Returns:
        Dict with all pipeline outputs.
    """
    cfg = config or DEFAULT_CONFIG
    test_ratio = 1.0 - train_ratio - val_ratio
    embargo = cfg.tb_max_hold_periods  # embargo = barrier lookforward to prevent leakage
    outputs: dict = {"config": cfg.model_dump(), "train_ratio": train_ratio,
                     "val_ratio": val_ratio, "test_ratio": test_ratio, "embargo": embargo}

    console.rule("[bold blue]NSN Trading Pipeline")
    console.print(f"Chains: {cfg.chains}")
    console.print(f"Universe: {cfg.max_universe_size} tokens")
    console.print(f"Timeframe: {cfg.ohlcv_timeframe} | History: {cfg.history_days}d")
    console.print(f"Split: {train_ratio:.0%} train / {val_ratio:.0%} val / {test_ratio:.0%} test "
                  f"(embargo={embargo} candles)")
    console.print()

    # ════════════════════════════════════════════════════════════
    # PHASE 1: DATA COLLECTION
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 1: Data Collection")

    if skip_collection:
        logger.info("Loading cached data from disk")
        data = _load_cached_data()
        if not data:
            logger.error("No cached data found — run with skip_collection=False")
            return outputs
    else:
        data: dict[str, pd.DataFrame] = {}
        try:
            client = NansenClient()
            collector = DataCollector(client=client, config=cfg)
            data = collector.collect_all()
            client.close()
        except (NansenAPIError, EnvironmentError) as e:
            logger.warning(f"Nansen API unavailable: {e}")

        # If OHLCV is missing/thin, supplement with CoinGecko
        ohlcv_ok = "ohlcv" in data and not data["ohlcv"].empty
        if ohlcv_ok:
            unique_prices = data["ohlcv"].groupby("token_address")["close"].nunique()
            good_tokens = (unique_prices > 5).sum()
            if good_tokens < 3:
                ohlcv_ok = False
                logger.warning(
                    f"Only {good_tokens} tokens with meaningful price data — "
                    f"supplementing with CoinGecko"
                )

        if not ohlcv_ok:
            console.print("[yellow]Fetching OHLCV from CoinGecko (free)...[/]")
            cg_ohlcv = fetch_coingecko_ohlcv(days=cfg.history_days)
            if not cg_ohlcv.empty:
                data["ohlcv"] = cg_ohlcv
                uni_path = RAW_DIR / "universe.parquet"
                if uni_path.exists():
                    data["universe"] = pd.read_parquet(uni_path)

    outputs["raw_data"] = {k: len(v) for k, v in data.items()}

    if "ohlcv" not in data or data["ohlcv"].empty:
        logger.error("PIPELINE ABORT: No OHLCV data collected")
        return outputs
    console.print(f"[green]✓[/] Collected {len(data)} datasets")

    # ════════════════════════════════════════════════════════════
    # PHASE 2: FEATURE ENGINEERING
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 2: Feature Engineering")

    features = build_feature_matrix(
        ohlcv=data["ohlcv"],
        sm_netflows=data.get("sm_netflows"),
        flow_intel=data.get("flow_intelligence"),
        indicators=data.get("indicators"),
        tgm_flows=data.get("tgm_flows_historical"),
        sm_holdings=data.get("sm_historical_holdings"),
        config=cfg,
    )
    outputs["feature_shape"] = features.shape

    if features.empty:
        logger.error("PIPELINE ABORT: Empty feature matrix")
        return outputs

    labeled_rows = features["label"].notna().sum()
    if labeled_rows == 0:
        logger.error("PIPELINE ABORT: No labeled rows — check OHLCV data quality")
        return outputs

    label_classes = features.loc[features["label"].notna(), "label"].nunique()
    if label_classes < 2:
        logger.error(f"PIPELINE ABORT: Only {label_classes} label class")
        return outputs

    console.print(f"[green]✓[/] Feature matrix: {features.shape} ({labeled_rows} labeled)")

    # ════════════════════════════════════════════════════════════
    # PHASE 3: TEMPORAL TRAIN / VAL / TEST SPLIT (with embargo)
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 3: Train/Val/Test Split")

    train_df, val_df, test_df = temporal_train_val_test_split(
        features, train_ratio=train_ratio, val_ratio=val_ratio,
        embargo_periods=embargo,
    )

    outputs["split"] = {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "embargo": embargo,
        "train_end": str(train_df["timestamp"].max()),
        "val_range": f"{val_df['timestamp'].min()} → {val_df['timestamp'].max()}",
        "test_start": str(test_df["timestamp"].min()),
    }

    for name, split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        dist = split["label"].value_counts(normalize=True).to_dict()
        logger.info(f"  {name} label distribution: {dist}")

    console.print(
        f"[green]✓[/] Train: {len(train_df)} (→ {train_df['timestamp'].max().date()}) | "
        f"Val: {len(val_df)} | "
        f"Test: {len(test_df)} ({test_df['timestamp'].min().date()} →) | "
        f"Embargo: {embargo} candles"
    )

    # ════════════════════════════════════════════════════════════
    # PHASE 4: MODEL TRAINING (on train split only)
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 4: Model Training (train set only)")

    model = SmartMoneyModel()
    n_splits = min(5, max(2, len(train_df) // 100))
    train_results = model.train(train_df, n_splits=n_splits)
    outputs["model"] = train_results

    mean_acc = train_results.get("mean_accuracy", 0)
    if mean_acc < 0.34:
        logger.warning(f"Model accuracy ({mean_acc:.1%}) is near random")
    console.print(
        f"[green]✓[/] Model trained: {mean_acc:.1%} CV accuracy, "
        f"{train_results['n_features']} features"
    )

    # ════════════════════════════════════════════════════════════
    # PHASE 5: VALIDATION SET EVALUATION (for tuning, not final)
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 5: Validation Evaluation")

    val_report = model.evaluate(val_df)
    outputs["val_evaluation"] = val_report
    val_acc = val_report.get("accuracy", 0)
    console.print(f"[green]✓[/] Val accuracy: {val_acc:.1%}")

    # ════════════════════════════════════════════════════════════
    # PHASE 6: HELD-OUT TEST EVALUATION (never seen during tuning)
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 6: Held-Out Test Evaluation")

    test_report = model.evaluate(test_df)
    outputs["test_evaluation"] = test_report
    test_acc = test_report.get("accuracy", 0)
    console.print(f"[green]✓[/] Test accuracy: {test_acc:.1%}")

    overfit_gap = mean_acc - test_acc
    if overfit_gap > 0.1:
        logger.warning(
            f"Overfitting: CV {mean_acc:.1%} vs test {test_acc:.1%} (gap={overfit_gap:.1%})"
        )
    else:
        logger.info(
            f"Generalization OK: CV {mean_acc:.1%} → test {test_acc:.1%} (gap={overfit_gap:.1%})"
        )

    # ════════════════════════════════════════════════════════════
    # PHASE 7: BACKTEST ON TEST SET (truly held-out)
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 7: Held-Out Test Backtest")

    test_predictions = model.predict(test_df)
    outputs["predictions_shape"] = test_predictions.shape

    test_start = test_df["timestamp"].min()
    test_ohlcv = data["ohlcv"][data["ohlcv"]["timestamp"] >= test_start].copy()

    backtester = Backtester(config=cfg)
    bt_result = backtester.run(test_predictions, test_ohlcv)
    outputs["backtest_oos"] = bt_result.metrics

    baseline = run_buy_and_hold_baseline(test_ohlcv, cfg.initial_capital)
    outputs["baseline_oos"] = baseline

    # In-sample backtest for comparison
    console.rule("[dim]In-Sample Backtest (for comparison)")
    train_predictions = model.predict(train_df)
    train_ohlcv = data["ohlcv"][data["ohlcv"]["timestamp"] <= train_df["timestamp"].max()].copy()
    bt_train = Backtester(config=cfg).run(train_predictions, train_ohlcv)
    outputs["backtest_insample"] = bt_train.metrics
    baseline_train = run_buy_and_hold_baseline(train_ohlcv, cfg.initial_capital)
    outputs["baseline_insample"] = baseline_train

    # ════════════════════════════════════════════════════════════
    # PHASE 8: LIVE SIGNALS
    # ════════════════════════════════════════════════════════════
    console.rule("[bold green]Phase 8: Live Signals")

    signal_gen = SignalGenerator(config=cfg)
    signals = signal_gen.generate(test_predictions)
    outputs["signals"] = [
        {"symbol": s.symbol, "action": s.action,
         "confidence": s.confidence, "chain": s.chain}
        for s in signals
    ]

    paper = PaperTrader(config=cfg)
    paper.execute_signals(signals)
    outputs["paper_trading"] = paper.summary()

    # ════════════════════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════════════════════
    console.rule("[bold blue]Pipeline Summary")
    _print_summary(
        outputs,
        insample=bt_train.metrics,
        oos=bt_result.metrics,
        baseline_is=baseline_train,
        baseline_oos=baseline,
        oos_report=test_report,
        val_report=val_report,
        mean_cv_acc=mean_acc,
    )

    return outputs


def _load_cached_data() -> dict[str, pd.DataFrame]:
    """Load previously collected data from Parquet files."""
    data = {}
    files = {
        "universe": RAW_DIR / "universe.parquet",
        "ohlcv": RAW_DIR / "ohlcv.parquet",
        "sm_netflows": RAW_DIR / "sm_netflows.parquet",
        "flow_intelligence": RAW_DIR / "flow_intelligence.parquet",
        "indicators": RAW_DIR / "indicators.parquet",
        "tgm_flows_historical": RAW_DIR / "tgm_flows_historical.parquet",
        "sm_historical_holdings": RAW_DIR / "sm_historical_holdings.parquet",
    }
    for name, path in files.items():
        if path.exists():
            data[name] = pd.read_parquet(path)
            logger.info(f"Loaded {name}: {len(data[name])} rows from {path}")
    return data


def _print_summary(
    outputs: dict,
    insample: dict,
    oos: dict,
    baseline_is: dict,
    baseline_oos: dict,
    oos_report: dict,
    val_report: dict,
    mean_cv_acc: float,
):
    """Print rich comparison: train vs val vs test."""

    # --- Model quality ---
    model_table = Table(title="Model Quality: Train → Val → Test")
    model_table.add_column("Metric", style="cyan")
    model_table.add_column("Value", style="green")
    model_table.add_row("CV Accuracy (train folds)", f"{mean_cv_acc:.1%}")
    model_table.add_row("Val Accuracy", f"{val_report.get('accuracy', 0):.1%}")
    model_table.add_row("Test Accuracy (held-out)", f"{oos_report.get('accuracy', 0):.1%}")
    gap = mean_cv_acc - oos_report.get("accuracy", 0)
    gap_style = "red" if gap > 0.1 else "green"
    model_table.add_row("Overfit Gap (CV→Test)", f"[{gap_style}]{gap:.1%}[/{gap_style}]")

    # Per-class test metrics
    for cls in ["buy", "sell", "hold"]:
        if cls in oos_report:
            p = oos_report[cls].get("precision", 0)
            r = oos_report[cls].get("recall", 0)
            f1 = oos_report[cls].get("f1-score", 0)
            model_table.add_row(f"  {cls} P/R/F1", f"{p:.2f} / {r:.2f} / {f1:.2f}")

    console.print(model_table)
    console.print()

    # --- Backtest comparison ---
    bt_table = Table(title="Backtest: In-Sample vs Out-of-Sample")
    bt_table.add_column("Metric", style="cyan")
    bt_table.add_column("In-Sample", style="yellow")
    bt_table.add_column("Out-of-Sample", style="green bold")
    bt_table.add_column("B&H (OOS)", style="dim")

    def _row(label, is_key, oos_key, bl_key=None, fmt=".1%", prefix=""):
        is_val = insample.get(is_key, 0)
        oos_val = oos.get(oos_key, 0)
        bl_val = baseline_oos.get(bl_key, 0) if bl_key else None

        is_str = f"{prefix}{is_val:{fmt}}" if is_val else "—"
        oos_str = f"{prefix}{oos_val:{fmt}}" if oos_val else "—"
        bl_str = f"{prefix}{bl_val:{fmt}}" if bl_val is not None else "—"
        bt_table.add_row(label, is_str, oos_str, bl_str)

    if oos.get("total_trades", 0) > 0 or insample.get("total_trades", 0) > 0:
        _row("Total Return", "total_return_pct", "total_return_pct", "total_return_pct")
        _row("Final Equity", "final_equity", "final_equity", "final_equity", fmt=",.0f", prefix="$")
        _row("Sharpe Ratio", "sharpe_ratio", "sharpe_ratio", fmt=".2f")
        _row("Max Drawdown", "max_drawdown_pct", "max_drawdown_pct")
        _row("Win Rate", "win_rate", "win_rate")
        _row("Total Trades", "total_trades", "total_trades", fmt="d")
        _row("Avg Hold (hrs)", "avg_hold_hours", "avg_hold_hours", fmt=".1f")
    else:
        bt_table.add_row("Status", "—", "No trades executed", "—")

    console.print(bt_table)
    console.print()

    # --- Sanity verdicts ---
    verdicts = Table(title="Sanity Checks")
    verdicts.add_column("Check", style="cyan")
    verdicts.add_column("Result")

    # 1. Overfit gap
    if gap <= 0.05:
        verdicts.add_row("Overfitting", "[green]PASS[/] — gap < 5%")
    elif gap <= 0.10:
        verdicts.add_row("Overfitting", "[yellow]WARN[/] — gap 5-10%")
    else:
        verdicts.add_row("Overfitting", f"[red]FAIL[/] — gap {gap:.1%}")

    # 2. OOS beats random
    oos_acc = oos_report.get("accuracy", 0)
    if oos_acc > 0.40:
        verdicts.add_row("OOS > random", f"[green]PASS[/] — {oos_acc:.1%} > 33%")
    elif oos_acc > 0.34:
        verdicts.add_row("OOS > random", f"[yellow]MARGINAL[/] — {oos_acc:.1%}")
    else:
        verdicts.add_row("OOS > random", f"[red]FAIL[/] — {oos_acc:.1%} ≈ random")

    # 3. OOS strategy beats buy-and-hold
    oos_ret = oos.get("total_return_pct", 0)
    bl_ret = baseline_oos.get("total_return_pct", 0)
    if oos_ret > bl_ret:
        verdicts.add_row("Beats B&H (OOS)", f"[green]PASS[/] — {oos_ret:.1%} > {bl_ret:.1%}")
    else:
        verdicts.add_row("Beats B&H (OOS)", f"[red]FAIL[/] — {oos_ret:.1%} ≤ {bl_ret:.1%}")

    # 4. Sharpe sanity
    oos_sharpe = oos.get("sharpe_ratio", 0)
    if 0 < oos_sharpe <= 3:
        verdicts.add_row("Sharpe realistic", f"[green]PASS[/] — {oos_sharpe:.2f}")
    elif oos_sharpe > 3:
        verdicts.add_row("Sharpe realistic", f"[yellow]WARN[/] — {oos_sharpe:.2f} (high)")
    else:
        verdicts.add_row("Sharpe realistic", f"[red]NEGATIVE[/] — {oos_sharpe:.2f}")

    # 5. Enough OOS trades
    oos_trades = oos.get("total_trades", 0)
    if oos_trades >= 20:
        verdicts.add_row("Sufficient trades", f"[green]PASS[/] — {oos_trades} trades")
    elif oos_trades >= 5:
        verdicts.add_row("Sufficient trades", f"[yellow]LOW[/] — {oos_trades} trades")
    else:
        verdicts.add_row("Sufficient trades", f"[red]FAIL[/] — {oos_trades} trades")

    console.print(verdicts)

    # --- Current signals ---
    if outputs.get("signals"):
        sig_table = Table(title="Current Signals")
        sig_table.add_column("Symbol")
        sig_table.add_column("Action")
        sig_table.add_column("Chain")
        sig_table.add_column("Confidence")

        for sig in outputs["signals"][:10]:
            style = "green" if sig["action"] == "buy" else "red"
            sig_table.add_row(
                sig["symbol"],
                f"[{style}]{sig['action'].upper()}[/{style}]",
                sig["chain"],
                f"{sig['confidence']:.2f}",
            )
        console.print(sig_table)


# --- CLI entry point ---

def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="NSN Trading Pipeline")
    parser.add_argument("--skip-collection", action="store_true", help="Use cached data")
    parser.add_argument("--chains", nargs="+", default=["solana", "base"])
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--history-days", type=int, default=90)
    parser.add_argument("--capital", type=float, default=10_000)
    parser.add_argument("--train-ratio", type=float, default=0.6,
                        help="Fraction for training (default: 0.6)")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Fraction for validation (default: 0.15)")
    args = parser.parse_args()

    config = StrategyConfig(
        chains=args.chains,
        max_universe_size=args.max_tokens,
        ohlcv_timeframe=args.timeframe,
        history_days=args.history_days,
        initial_capital=args.capital,
    )

    run_pipeline(config=config, skip_collection=args.skip_collection,
                 train_ratio=args.train_ratio, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()
