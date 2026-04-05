"""Backtesting engine: walk-forward simulation with realistic costs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger

from nsn.config import DEFAULT_CONFIG, PROCESSED_DIR, StrategyConfig


@dataclass
class Trade:
    token_address: str
    symbol: str
    chain: str
    entry_time: pd.Timestamp
    entry_price: float
    direction: int  # 1 = long
    size_usd: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.DataFrame
    metrics: dict
    config: StrategyConfig


class Backtester:
    """Walk-forward backtester with position management."""

    def __init__(self, config: StrategyConfig | None = None):
        self.config = config or DEFAULT_CONFIG

    def run(
        self,
        predictions: pd.DataFrame,
        ohlcv: pd.DataFrame,
    ) -> BacktestResult:
        """Run backtest on model predictions against OHLCV data.

        predictions: DataFrame with columns [timestamp, token_address, chain, symbol,
                     close, pred_label, confidence]
        ohlcv: Full OHLCV data for slippage/execution simulation.
        """
        logger.info("=" * 60)
        logger.info("BACKTESTING")
        logger.info("=" * 60)

        cfg = self.config
        capital = cfg.initial_capital
        cash = capital
        positions: dict[str, Trade] = {}  # token_address → Trade
        trades: list[Trade] = []
        equity_history: list[dict] = []

        slippage = cfg.slippage_bps / 10_000
        fees = cfg.fee_bps / 10_000

        # Sort predictions chronologically
        preds = predictions.sort_values("timestamp").copy()
        timestamps = preds["timestamp"].unique()

        logger.info(
            f"  Capital: ${capital:,.0f} | Max positions: {cfg.max_positions} | "
            f"Slippage: {cfg.slippage_bps}bps | Fees: {cfg.fee_bps}bps"
        )
        logger.info(f"  Simulating {len(timestamps)} time steps")

        for ts in timestamps:
            step = preds[preds["timestamp"] == ts]

            # --- Check exits ---
            closed_addrs = []
            for addr, pos in positions.items():
                row = step[step["token_address"] == addr]
                if row.empty:
                    continue
                current_price = row.iloc[0]["close"]

                # Exit conditions
                exit_reason = None

                # 1. Trailing stop
                pnl_pct = (current_price - pos.entry_price) / pos.entry_price
                if pnl_pct < -cfg.trailing_stop_pct:
                    exit_reason = "stop_loss"

                # 2. Model says sell
                if row.iloc[0].get("pred_label", 0) == -1:
                    exit_reason = "model_sell"

                # 3. Max hold period
                hold_hours = (ts - pos.entry_time).total_seconds() / 3600
                if hold_hours > cfg.max_hold_days * 24:
                    exit_reason = "max_hold"

                if exit_reason:
                    exit_price = current_price * (1 - slippage)  # slippage on sell
                    cost = pos.size_usd * fees
                    pnl_usd = pos.size_usd * (exit_price / pos.entry_price - 1) - cost
                    pos.exit_time = ts
                    pos.exit_price = exit_price
                    pos.pnl_usd = pnl_usd
                    pos.pnl_pct = pnl_usd / pos.size_usd
                    pos.exit_reason = exit_reason
                    cash += pos.size_usd + pnl_usd
                    trades.append(pos)
                    closed_addrs.append(addr)

            for addr in closed_addrs:
                del positions[addr]

            # --- Check entries ---
            if len(positions) < cfg.max_positions:
                buy_signals = step[step["pred_label"] == 1].sort_values(
                    "confidence", ascending=False
                )
                for _, sig in buy_signals.iterrows():
                    if len(positions) >= cfg.max_positions:
                        break
                    addr = sig["token_address"]
                    if addr in positions:
                        continue

                    # Equal weight sizing
                    size = min(
                        cash / (cfg.max_positions - len(positions)),
                        cash,
                    )
                    if size < 10:  # minimum trade size
                        continue

                    entry_price = sig["close"] * (1 + slippage)  # slippage on buy
                    cost = size * fees
                    cash -= size

                    positions[addr] = Trade(
                        token_address=addr,
                        symbol=sig.get("symbol", addr[:8]),
                        chain=sig.get("chain", ""),
                        entry_time=ts,
                        entry_price=entry_price,
                        direction=1,
                        size_usd=size - cost,
                    )

            # --- Record equity ---
            pos_value = sum(
                pos.size_usd * (
                    step[step["token_address"] == addr].iloc[0]["close"] / pos.entry_price
                    if not step[step["token_address"] == addr].empty
                    else 1.0
                )
                for addr, pos in positions.items()
            )
            equity_history.append({
                "timestamp": ts,
                "cash": cash,
                "positions_value": pos_value,
                "total_equity": cash + pos_value,
                "n_positions": len(positions),
            })

        # Close remaining positions at last price
        for addr, pos in positions.items():
            last = preds[preds["token_address"] == addr]
            if last.empty:
                continue
            last_price = last.iloc[-1]["close"] * (1 - slippage)
            cost = pos.size_usd * fees
            pnl_usd = pos.size_usd * (last_price / pos.entry_price - 1) - cost
            pos.exit_time = timestamps[-1]
            pos.exit_price = last_price
            pos.pnl_usd = pnl_usd
            pos.pnl_pct = pnl_usd / pos.size_usd
            pos.exit_reason = "end_of_backtest"
            trades.append(pos)

        equity_df = pd.DataFrame(equity_history)
        metrics = self._compute_metrics(trades, equity_df, capital)

        result = BacktestResult(
            trades=trades,
            equity_curve=equity_df,
            metrics=metrics,
            config=cfg,
        )

        self._log_results(result)
        self._save_results(result)

        return result

    def _compute_metrics(
        self, trades: list[Trade], equity: pd.DataFrame, initial_capital: float
    ) -> dict:
        if not trades:
            return {"total_trades": 0, "note": "No trades executed"}

        pnls = [t.pnl_usd for t in trades]
        pnl_pcts = [t.pnl_pct for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        final_equity = equity["total_equity"].iloc[-1] if not equity.empty else initial_capital
        total_return = (final_equity - initial_capital) / initial_capital

        # Sharpe (annualized, assuming 4h bars → 6 per day → ~2190 per year)
        if not equity.empty and len(equity) > 1:
            returns = equity["total_equity"].pct_change().dropna()
            sharpe = (
                returns.mean() / returns.std() * np.sqrt(2190)
                if returns.std() > 0
                else 0
            )
            max_dd = self._max_drawdown(equity["total_equity"])
        else:
            sharpe = 0.0
            max_dd = 0.0

        return {
            "total_trades": len(trades),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / len(trades) if trades else 0,
            "total_pnl_usd": sum(pnls),
            "total_return_pct": total_return,
            "avg_pnl_pct": np.mean(pnl_pcts) if pnl_pcts else 0,
            "max_win_pct": max(pnl_pcts) if pnl_pcts else 0,
            "max_loss_pct": min(pnl_pcts) if pnl_pcts else 0,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": max_dd,
            "final_equity": final_equity,
            "initial_capital": initial_capital,
            "avg_hold_hours": np.mean([
                (t.exit_time - t.entry_time).total_seconds() / 3600
                for t in trades if t.exit_time is not None
            ]) if trades else 0,
            "exit_reasons": pd.Series([t.exit_reason for t in trades]).value_counts().to_dict(),
        }

    @staticmethod
    def _max_drawdown(equity_series: pd.Series) -> float:
        peak = equity_series.expanding().max()
        dd = (equity_series - peak) / peak
        return abs(dd.min()) if len(dd) > 0 else 0.0

    def _log_results(self, result: BacktestResult):
        m = result.metrics
        logger.info("=" * 60)
        logger.info("BACKTEST RESULTS")
        logger.info("=" * 60)

        if m.get("total_trades", 0) == 0:
            logger.warning("  No trades were executed")
            return

        logger.info(f"  Total trades:     {m['total_trades']}")
        logger.info(f"  Win rate:         {m['win_rate']:.1%}")
        logger.info(f"  Total PnL:        ${m['total_pnl_usd']:,.2f}")
        logger.info(f"  Total return:     {m['total_return_pct']:.1%}")
        logger.info(f"  Sharpe ratio:     {m['sharpe_ratio']:.2f}")
        logger.info(f"  Max drawdown:     {m['max_drawdown_pct']:.1%}")
        logger.info(f"  Avg hold (hours): {m['avg_hold_hours']:.1f}")
        logger.info(f"  Final equity:     ${m['final_equity']:,.2f}")
        logger.info(f"  Exit reasons:     {m['exit_reasons']}")

        # Sanity checks
        issues = []
        if m["win_rate"] > 0.9:
            issues.append("Win rate suspiciously high (>90%) — check for lookahead bias")
        if m["sharpe_ratio"] > 5:
            issues.append("Sharpe >5 — likely overfitting or data issue")
        if m["total_trades"] < 10:
            issues.append("Very few trades — results not statistically significant")
        if m["max_drawdown_pct"] > 0.5:
            issues.append("Max drawdown >50% — high risk strategy")

        if issues:
            logger.warning("SANITY WARNINGS:")
            for issue in issues:
                logger.warning(f"  ⚠ {issue}")

    def _save_results(self, result: BacktestResult):
        # Save equity curve
        if not result.equity_curve.empty:
            result.equity_curve.to_parquet(
                PROCESSED_DIR / "equity_curve.parquet", index=False
            )

        # Save trades
        if result.trades:
            trades_df = pd.DataFrame([
                {
                    "token_address": t.token_address,
                    "symbol": t.symbol,
                    "chain": t.chain,
                    "entry_time": t.entry_time,
                    "entry_price": t.entry_price,
                    "exit_time": t.exit_time,
                    "exit_price": t.exit_price,
                    "size_usd": t.size_usd,
                    "pnl_usd": t.pnl_usd,
                    "pnl_pct": t.pnl_pct,
                    "exit_reason": t.exit_reason,
                }
                for t in result.trades
            ])
            trades_df.to_parquet(PROCESSED_DIR / "trades.parquet", index=False)
            logger.info(f"  Saved {len(trades_df)} trades to {PROCESSED_DIR / 'trades.parquet'}")


def run_buy_and_hold_baseline(ohlcv: pd.DataFrame, initial_capital: float) -> dict:
    """Simple buy-and-hold baseline for comparison."""
    if ohlcv.empty:
        return {"total_return_pct": 0, "note": "no data"}

    # Equal weight across all tokens at first timestamp
    tokens = ohlcv.groupby("token_address")
    n_tokens = tokens.ngroups
    alloc = initial_capital / n_tokens

    total_value = 0
    for addr, group in tokens:
        group = group.sort_values("timestamp")
        entry = group.iloc[0]["close"]
        exit_ = group.iloc[-1]["close"]
        total_value += alloc * (exit_ / entry)

    total_return = (total_value - initial_capital) / initial_capital

    logger.info(f"  Buy-and-hold baseline: {total_return:.1%} return")
    return {
        "total_return_pct": total_return,
        "final_equity": total_value,
        "n_tokens": n_tokens,
    }
