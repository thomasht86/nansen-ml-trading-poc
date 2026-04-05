"""Configuration and constants."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

for d in (RAW_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- API ---
NANSEN_BASE_URL = "https://api.nansen.ai/api/v1"


def get_api_key() -> str:
    key = os.environ.get("NANSEN_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "NANSEN_API_KEY environment variable is not set. "
            "Get your key at https://app.nansen.ai/settings/api"
        )
    return key


# --- Strategy defaults ---
class StrategyConfig(BaseModel):
    # Universe
    chains: list[str] = Field(default=["solana", "base"])
    min_liquidity_usd: float = 100_000
    min_token_age_days: int = 7
    max_universe_size: int = 50

    # Signal
    sm_netflow_timeframe: str = "24h"
    momentum_threshold: str = "bullish"

    # Position management (Optuna-tuned)
    max_positions: int = 7
    trailing_stop_pct: float = 0.1305
    max_hold_days: int = 7

    # Backtest
    slippage_bps: int = 50  # 0.5%
    fee_bps: int = 30  # 0.3%
    initial_capital: float = 10_000.0

    # OHLCV
    ohlcv_timeframe: str = "4h"
    history_days: int = 90

    # Triple Barrier labelling (Optuna-tuned)
    tb_take_profit: float = 0.0722  # upper barrier: +7.2% (let winners run)
    tb_stop_loss: float = 0.0101  # lower barrier: -1.0% (cut losers fast)
    tb_max_hold_periods: int = 18  # vertical barrier: 18 candles (3 days at 4h tf)
    tb_vol_window: int = 20  # window for dynamic barrier sizing (0 = fixed barriers)


DEFAULT_CONFIG = StrategyConfig()
