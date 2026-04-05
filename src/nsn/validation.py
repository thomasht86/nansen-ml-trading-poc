"""Data validation models and sanity checks."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from loguru import logger
from pydantic import BaseModel, Field, field_validator


# --- Pydantic models for API response validation ---


class OHLCVCandle(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    volume_usd: float | None = None
    market_cap: float | None = None

    @field_validator("high")
    @classmethod
    def high_gte_low(cls, v: float, info) -> float:
        low = info.data.get("low")
        if low is not None and v < low:
            raise ValueError(f"high ({v}) < low ({low})")
        return v

    @field_validator("open", "high", "low", "close")
    @classmethod
    def price_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Price must be positive, got {v}")
        return v


class TokenScreenerEntry(BaseModel):
    token_address: str
    token_name: str | None = None
    token_symbol: str | None = None
    chain: str
    price: float | None = None
    market_cap: float | None = None
    liquidity: float | None = None
    volume_24h: float | None = None
    token_age_days: float | None = None


class SmartMoneyNetflow(BaseModel):
    token_address: str
    token_symbol: str | None = None
    chain: str
    net_flow_usd: float | None = None
    trader_count: int | None = None
    market_cap: float | None = None


class FlowIntelligenceEntry(BaseModel):
    segment: str  # e.g. "Public Figures", "Whales", "Smart Traders"
    net_flow_usd: float = 0.0
    avg_flow_usd: float = 0.0
    wallet_count: int = 0


class NansenIndicator(BaseModel):
    name: str
    category: str  # "risk" or "reward"
    score: str | None = None  # "low"/"medium"/"high" or "bearish"/"neutral"/"bullish"
    signal: float | None = None
    signal_percentile: float | None = None


class TokenDataBundle(BaseModel):
    """All collected data for a single token."""

    token_address: str
    chain: str
    symbol: str | None = None
    ohlcv: list[OHLCVCandle] = Field(default_factory=list)
    sm_netflows: list[SmartMoneyNetflow] = Field(default_factory=list)
    flow_intelligence: list[FlowIntelligenceEntry] = Field(default_factory=list)
    indicators: list[NansenIndicator] = Field(default_factory=list)
    collected_at: datetime = Field(default_factory=datetime.utcnow)


# --- Sanity check functions ---


def check_ohlcv_sanity(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Validate OHLCV DataFrame and log issues."""
    prefix = f"[{label}] " if label else ""
    issues = []

    if df.empty:
        logger.warning(f"{prefix}OHLCV DataFrame is empty")
        return df

    # Check required columns
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{prefix}Missing OHLCV columns: {missing}")

    # Check for nulls in price columns
    null_counts = df[["open", "high", "low", "close"]].isnull().sum()
    if null_counts.any():
        issues.append(f"Null prices: {null_counts[null_counts > 0].to_dict()}")

    # Check high >= low
    violations = (df["high"] < df["low"]).sum()
    if violations > 0:
        issues.append(f"{violations} candles where high < low")

    # Check for duplicate timestamps
    dupes = df["timestamp"].duplicated().sum()
    if dupes > 0:
        issues.append(f"{dupes} duplicate timestamps")
        df = df.drop_duplicates(subset="timestamp", keep="last")

    # Check chronological order
    if not df["timestamp"].is_monotonic_increasing:
        issues.append("Timestamps not in chronological order — sorting")
        df = df.sort_values("timestamp").reset_index(drop=True)

    # Check for extreme price jumps (>1000x in single candle)
    if len(df) > 1:
        returns = df["close"].pct_change().abs()
        extreme = (returns > 10).sum()  # >1000% move
        if extreme > 0:
            issues.append(f"{extreme} candles with >1000% price change")

    # Report
    if issues:
        for issue in issues:
            logger.warning(f"{prefix}{issue}")
    else:
        logger.info(
            f"{prefix}OHLCV OK: {len(df)} candles, "
            f"{df['timestamp'].min()} → {df['timestamp'].max()}"
        )

    return df


def check_features_sanity(df: pd.DataFrame, label: str = "") -> dict:
    """Validate feature DataFrame and return a report dict."""
    prefix = f"[{label}] " if label else ""
    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "null_pct": {},
        "inf_count": {},
        "constant_cols": [],
        "issues": [],
    }

    if df.empty:
        report["issues"].append("Feature DataFrame is empty")
        logger.warning(f"{prefix}Feature DataFrame is empty")
        return report

    # Null percentage per column
    null_pct = df.isnull().mean()
    high_null = null_pct[null_pct > 0.5]
    if not high_null.empty:
        report["null_pct"] = high_null.to_dict()
        report["issues"].append(
            f"{len(high_null)} columns with >50% nulls: {list(high_null.index)}"
        )

    # Infinite values
    numeric = df.select_dtypes(include="number")
    inf_counts = numeric.apply(lambda c: c.isin([float("inf"), float("-inf")]).sum())
    has_inf = inf_counts[inf_counts > 0]
    if not has_inf.empty:
        report["inf_count"] = has_inf.to_dict()
        report["issues"].append(f"Infinite values in: {list(has_inf.index)}")

    # Constant columns (zero variance)
    constant = [c for c in numeric.columns if numeric[c].nunique() <= 1]
    if constant:
        report["constant_cols"] = constant
        report["issues"].append(f"Constant columns: {constant}")

    # Report
    if report["issues"]:
        for issue in report["issues"]:
            logger.warning(f"{prefix}{issue}")
    else:
        logger.info(
            f"{prefix}Features OK: {report['rows']} rows x {report['columns']} cols, "
            f"max null%={null_pct.max():.1%}"
        )

    return report


def check_labels_sanity(labels: pd.Series, label: str = "") -> dict:
    """Validate ML labels distribution."""
    prefix = f"[{label}] " if label else ""
    dist = labels.value_counts(normalize=True)
    report = {
        "distribution": dist.to_dict(),
        "total": len(labels),
        "issues": [],
    }

    # Check for extreme imbalance
    if dist.min() < 0.05:
        report["issues"].append(
            f"Severe class imbalance: smallest class is {dist.min():.1%}"
        )

    # Check we have at least 2 classes
    if labels.nunique() < 2:
        report["issues"].append(f"Only {labels.nunique()} class(es) — need at least 2")

    if report["issues"]:
        for issue in report["issues"]:
            logger.warning(f"{prefix}{issue}")
    else:
        logger.info(f"{prefix}Labels OK: {dist.to_dict()}")

    return report
