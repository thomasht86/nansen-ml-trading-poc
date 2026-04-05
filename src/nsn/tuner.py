"""Optuna-based hyperparameter tuning for Triple Barrier + LightGBM."""

from __future__ import annotations

import optuna
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table

from nsn.backtest import Backtester
from nsn.config import PROCESSED_DIR, StrategyConfig
from nsn.features import build_feature_matrix
from nsn.model import SmartMoneyModel, temporal_train_val_test_split

console = Console()

# Suppress Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def create_objective(
    ohlcv: pd.DataFrame,
    data: dict[str, pd.DataFrame],
    train_ratio: float = 0.6,
    val_ratio: float = 0.15,
):
    """Create an Optuna objective that tunes barrier params + LightGBM params.

    Maximizes a composite score: OOS accuracy + 0.5 * (OOS return - B&H return).
    This rewards both classification quality and profitable backtesting.
    """

    def objective(trial: optuna.Trial) -> float:
        # ── Triple Barrier params ──
        tb_take_profit = trial.suggest_float("tb_take_profit", 0.02, 0.10)
        tb_stop_loss = trial.suggest_float("tb_stop_loss", 0.01, 0.08)
        tb_max_hold = trial.suggest_int("tb_max_hold_periods", 3, 18)

        # ── LightGBM params ──
        lgb_params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "verbose": -1,
            "n_jobs": -1,
            "seed": 42,
        }

        # ── Backtest params ──
        max_positions = trial.suggest_int("max_positions", 3, 8)
        trailing_stop = trial.suggest_float("trailing_stop_pct", 0.05, 0.20)

        cfg = StrategyConfig(
            tb_take_profit=tb_take_profit,
            tb_stop_loss=tb_stop_loss,
            tb_max_hold_periods=tb_max_hold,
            max_positions=max_positions,
            trailing_stop_pct=trailing_stop,
        )

        # ── Build features + labels with these barrier params ──
        try:
            features = build_feature_matrix(
                ohlcv=ohlcv,
                sm_netflows=data.get("sm_netflows"),
                flow_intel=data.get("flow_intelligence"),
                indicators=data.get("indicators"),
                tgm_flows=data.get("tgm_flows_historical"),
                sm_holdings=data.get("sm_historical_holdings"),
                config=cfg,
            )
        except Exception:
            return float("-inf")

        labeled = features["label"].notna().sum()
        if labeled < 100 or features["label"].nunique() < 2:
            return float("-inf")

        # ── Train/val/test split (Optuna scores on val, test stays held-out) ──
        embargo = cfg.tb_max_hold_periods
        train_df, val_df, _test_df = temporal_train_val_test_split(
            features, train_ratio=train_ratio, val_ratio=val_ratio,
            embargo_periods=embargo,
        )
        if len(train_df) < 50 or len(val_df) < 20:
            return float("-inf")

        # ── Train model ──
        model = SmartMoneyModel(params=lgb_params)
        n_splits = min(3, max(2, len(train_df) // 200))
        try:
            model.train(train_df, n_splits=n_splits, num_boost_round=200,
                        early_stopping_rounds=20)
        except Exception:
            return float("-inf")

        # ── Evaluate on VALIDATION set (not test — test stays untouched) ──
        oos_report = model.evaluate(val_df)
        oos_acc = oos_report.get("accuracy", 0)

        # ── Backtest on validation period ──
        val_preds = model.predict(val_df)
        val_start = val_df["timestamp"].min()
        val_end = val_df["timestamp"].max()
        val_ohlcv = ohlcv[
            (ohlcv["timestamp"] >= val_start) & (ohlcv["timestamp"] <= val_end)
        ].copy()

        bt = Backtester(config=cfg)
        result = bt.run(val_preds, val_ohlcv)
        oos_return = result.metrics.get("total_return_pct", -1)
        oos_sharpe = result.metrics.get("sharpe_ratio", -10)
        oos_trades = result.metrics.get("total_trades", 0)
        oos_winrate = result.metrics.get("win_rate", 0)

        # B&H baseline on val period
        from nsn.backtest import run_buy_and_hold_baseline
        bh = run_buy_and_hold_baseline(val_ohlcv, cfg.initial_capital)
        bh_return = bh.get("total_return_pct", 0)

        # ── Composite score ──
        # Reward: OOS accuracy, beating B&H, positive Sharpe, enough trades
        excess_return = oos_return - bh_return
        trade_penalty = 0 if oos_trades >= 10 else -0.1

        score = oos_acc + 0.3 * max(excess_return, -0.5) + 0.1 * min(oos_sharpe, 3) + trade_penalty

        # Log key metrics for the trial
        trial.set_user_attr("oos_accuracy", oos_acc)
        trial.set_user_attr("oos_return", oos_return)
        trial.set_user_attr("oos_sharpe", oos_sharpe)
        trial.set_user_attr("oos_winrate", oos_winrate)
        trial.set_user_attr("oos_trades", oos_trades)
        trial.set_user_attr("bh_return", bh_return)
        trial.set_user_attr("excess_return", excess_return)

        return score

    return objective


def run_tuning(
    data: dict[str, pd.DataFrame],
    n_trials: int = 50,
    train_ratio: float = 0.7,
) -> dict:
    """Run Optuna hyperparameter search and return best config."""
    ohlcv = data["ohlcv"]

    console.rule("[bold magenta]Optuna Hyperparameter Tuning")
    console.print(f"Trials: {n_trials} | Train ratio: {train_ratio}")

    # Suppress loguru during tuning
    logger.disable("nsn")

    study = optuna.create_study(
        direction="maximize",
        study_name="nsn_triple_barrier_lgbm",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.NopPruner(),
    )

    objective = create_objective(ohlcv, data, train_ratio)

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # Re-enable logging
    logger.enable("nsn")

    # ── Results ──
    best = study.best_trial
    console.rule("[bold green]Tuning Complete")

    # Best params table
    param_table = Table(title=f"Best Trial #{best.number} (score={best.value:.4f})")
    param_table.add_column("Parameter", style="cyan")
    param_table.add_column("Value", style="green")

    for k, v in sorted(best.params.items()):
        param_table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))

    console.print(param_table)

    # Metrics table
    metrics_table = Table(title="Best Trial OOS Metrics")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="green")

    for k in ["oos_accuracy", "oos_return", "oos_sharpe", "oos_winrate", "oos_trades",
              "bh_return", "excess_return"]:
        v = best.user_attrs.get(k, "?")
        if isinstance(v, float):
            metrics_table.add_row(k, f"{v:.3f}")
        else:
            metrics_table.add_row(k, str(v))

    console.print(metrics_table)

    # Top 5 trials
    top_table = Table(title="Top 5 Trials")
    top_table.add_column("#", style="dim")
    top_table.add_column("Score")
    top_table.add_column("OOS Acc")
    top_table.add_column("OOS Ret")
    top_table.add_column("Sharpe")
    top_table.add_column("Win%")
    top_table.add_column("Trades")

    sorted_trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else float("-inf"), reverse=True)
    for t in sorted_trials[:5]:
        if t.value is None:
            continue
        top_table.add_row(
            str(t.number),
            f"{t.value:.3f}",
            f"{t.user_attrs.get('oos_accuracy', 0):.1%}",
            f"{t.user_attrs.get('oos_return', 0):.1%}",
            f"{t.user_attrs.get('oos_sharpe', 0):.2f}",
            f"{t.user_attrs.get('oos_winrate', 0):.1%}",
            str(t.user_attrs.get('oos_trades', 0)),
        )

    console.print(top_table)

    return {
        "best_params": best.params,
        "best_score": best.value,
        "best_metrics": best.user_attrs,
        "study": study,
    }
