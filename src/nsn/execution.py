"""Live signal generation and execution bridge.

This module bridges ML predictions to the Nansen Trading skill
for DEX execution on Solana/Base. Includes paper trading mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
from loguru import logger

from nsn.config import DEFAULT_CONFIG, PROCESSED_DIR, StrategyConfig


@dataclass
class Signal:
    token_address: str
    symbol: str
    chain: str
    action: str  # "buy", "sell", "hold"
    confidence: float
    price: float
    timestamp: datetime
    rationale: str = ""


@dataclass
class PaperPosition:
    token_address: str
    symbol: str
    chain: str
    entry_price: float
    size_usd: float
    entry_time: datetime


class SignalGenerator:
    """Generate trading signals from model predictions."""

    def __init__(self, config: StrategyConfig | None = None):
        self.config = config or DEFAULT_CONFIG

    def generate(self, predictions: pd.DataFrame) -> list[Signal]:
        """Convert model predictions to actionable signals.

        Filters by confidence and deduplicates per token.
        """
        if predictions.empty:
            return []

        # Get latest prediction per token
        latest = (
            predictions.sort_values("timestamp")
            .groupby("token_address")
            .last()
            .reset_index()
        )

        signals = []
        for _, row in latest.iterrows():
            label = row.get("pred_label", 0)
            if label == 0:  # hold — no signal
                continue

            action = "buy" if label == 1 else "sell"
            confidence = row.get("confidence", 0)

            # Require minimum confidence
            if confidence < 0.4:
                continue

            signal = Signal(
                token_address=row["token_address"],
                symbol=row.get("symbol", row["token_address"][:8]),
                chain=row.get("chain", ""),
                action=action,
                confidence=confidence,
                price=row.get("close", 0),
                timestamp=row.get("timestamp", datetime.utcnow()),
                rationale=f"ML {action} signal (conf={confidence:.2f})",
            )
            signals.append(signal)

        # Sort by confidence
        signals.sort(key=lambda s: s.confidence, reverse=True)

        logger.info(
            f"Generated {len(signals)} signals: "
            f"{sum(1 for s in signals if s.action == 'buy')} buy, "
            f"{sum(1 for s in signals if s.action == 'sell')} sell"
        )
        return signals


class PaperTrader:
    """Paper trading: simulate execution without real trades."""

    def __init__(self, config: StrategyConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self.cash = self.config.initial_capital
        self.positions: dict[str, PaperPosition] = {}
        self.trade_log: list[dict] = []

    def execute_signals(self, signals: list[Signal]) -> list[dict]:
        """Process signals and update paper positions."""
        actions = []

        for signal in signals:
            if signal.action == "sell" and signal.token_address in self.positions:
                action = self._close_position(signal)
                if action:
                    actions.append(action)

            elif signal.action == "buy" and signal.token_address not in self.positions:
                if len(self.positions) >= self.config.max_positions:
                    logger.debug(f"Max positions reached, skipping {signal.symbol}")
                    continue
                action = self._open_position(signal)
                if action:
                    actions.append(action)

        return actions

    def _open_position(self, signal: Signal) -> dict | None:
        slots = self.config.max_positions - len(self.positions)
        size = min(self.cash / slots, self.cash) if slots > 0 else 0
        if size < 10:
            return None

        slippage = self.config.slippage_bps / 10_000
        fee = size * self.config.fee_bps / 10_000
        entry_price = signal.price * (1 + slippage)

        self.cash -= size
        self.positions[signal.token_address] = PaperPosition(
            token_address=signal.token_address,
            symbol=signal.symbol,
            chain=signal.chain,
            entry_price=entry_price,
            size_usd=size - fee,
            entry_time=signal.timestamp,
        )

        action = {
            "action": "BUY",
            "symbol": signal.symbol,
            "chain": signal.chain,
            "size_usd": size,
            "price": entry_price,
            "confidence": signal.confidence,
            "timestamp": signal.timestamp,
            "mode": "PAPER",
        }
        self.trade_log.append(action)
        logger.info(
            f"  [PAPER] BUY {signal.symbol} ${size:,.0f} @ {entry_price:.6f} "
            f"(conf={signal.confidence:.2f})"
        )
        return action

    def _close_position(self, signal: Signal) -> dict | None:
        pos = self.positions.pop(signal.token_address, None)
        if not pos:
            return None

        slippage = self.config.slippage_bps / 10_000
        fee = pos.size_usd * self.config.fee_bps / 10_000
        exit_price = signal.price * (1 - slippage)
        pnl = pos.size_usd * (exit_price / pos.entry_price - 1) - fee
        self.cash += pos.size_usd + pnl

        action = {
            "action": "SELL",
            "symbol": signal.symbol,
            "chain": signal.chain,
            "size_usd": pos.size_usd,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "pnl_usd": pnl,
            "pnl_pct": pnl / pos.size_usd,
            "timestamp": signal.timestamp,
            "mode": "PAPER",
        }
        self.trade_log.append(action)
        logger.info(
            f"  [PAPER] SELL {signal.symbol} PnL=${pnl:,.2f} ({pnl / pos.size_usd:.1%})"
        )
        return action

    def summary(self) -> dict:
        """Current paper trading state."""
        return {
            "cash": self.cash,
            "n_positions": len(self.positions),
            "positions": {
                addr: {"symbol": p.symbol, "size_usd": p.size_usd, "entry_price": p.entry_price}
                for addr, p in self.positions.items()
            },
            "total_trades": len(self.trade_log),
            "trade_log": self.trade_log,
        }


def format_execution_command(signal: Signal, size_usd: float) -> str:
    """Format a signal as a Nansen Trading skill command.

    This is the bridge to real execution via the `nansen-trading` skill.
    Returns the command string that would be passed to the skill.
    """
    if signal.action == "buy":
        return (
            f"nansen swap --chain {signal.chain} "
            f"--from USDC --to {signal.token_address} "
            f"--amount {size_usd:.2f} "
            f"--slippage {DEFAULT_CONFIG.slippage_bps / 100:.1f}"
        )
    else:
        return (
            f"nansen swap --chain {signal.chain} "
            f"--from {signal.token_address} --to USDC "
            f"--amount ALL "
            f"--slippage {DEFAULT_CONFIG.slippage_bps / 100:.1f}"
        )
