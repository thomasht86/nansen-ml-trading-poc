"""Feature engineering: technical indicators + on-chain signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import ta
from loguru import logger

from nsn.config import PROCESSED_DIR, StrategyConfig, DEFAULT_CONFIG
from nsn.validation import check_features_sanity


def compute_technical_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Add all available technical indicators + custom derived features.

    Uses ta.add_all_ta_features() for 86 indicators (trend, momentum,
    volatility, volume) then adds multi-timeframe returns, cross-over
    signals, and regime features. LightGBM handles feature selection.
    """
    if ohlcv.empty:
        return ohlcv

    def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values("timestamp").copy()
        c, v = df["close"], df["volume"]

        # ── 1. All 86 ta-lib indicators in one call ──
        df = ta.add_all_ta_features(
            df, open="open", high="high", low="low",
            close="close", volume="volume", fillna=False,
        )
        # Defragment after ta's many inserts
        df = df.copy()

        # ── 2-9. Compute all custom features as dict, concat once ──
        feat: dict[str, pd.Series] = {}

        # Multi-timeframe returns
        for p in (1, 2, 3, 6, 12, 24):
            feat[f"return_{p}"] = c.pct_change(p)

        # Rolling volatility
        ret1 = c.pct_change()
        for w in (6, 12, 24, 48):
            feat[f"volatility_{w}"] = ret1.rolling(w).std()

        # Volume features
        for w in (6, 12, 24):
            vol_ma = v.rolling(w).mean()
            feat[f"volume_ratio_{w}"] = v / vol_ma.replace(0, np.nan)
        feat["volume_change_1"] = v.pct_change(1)
        feat["volume_change_6"] = v.pct_change(6)

        # Price relative to moving averages
        for w in (7, 14, 25, 50):
            sma = c.rolling(w).mean()
            feat[f"price_vs_sma{w}"] = (c - sma) / sma.replace(0, np.nan)

        # Cross-over signals
        sma7 = c.rolling(7).mean()
        sma25 = c.rolling(25).mean()
        ema12 = c.ewm(span=12).mean()
        ema26 = c.ewm(span=26).mean()
        feat["sma_7_25_cross"] = (sma7 > sma25).astype(int)
        feat["ema_12_26_cross"] = (ema12 > ema26).astype(int)
        feat["price_above_sma50"] = (c > c.rolling(50).mean()).astype(int)

        # Candle body / wick features
        body = (df["close"] - df["open"]).abs()
        full_range = (df["high"] - df["low"]).replace(0, np.nan)
        feat["candle_body_pct"] = body / full_range
        feat["upper_wick_pct"] = (df["high"] - df[["open", "close"]].max(axis=1)) / full_range
        feat["lower_wick_pct"] = (df[["open", "close"]].min(axis=1) - df["low"]) / full_range
        feat["candle_direction"] = (df["close"] > df["open"]).astype(int)

        # Rolling higher-highs / lower-lows (regime)
        feat["higher_high_3"] = (df["high"] > df["high"].shift(1)).rolling(3).sum()
        feat["lower_low_3"] = (df["low"] < df["low"].shift(1)).rolling(3).sum()

        # Mean reversion signals
        feat["zscore_20"] = (c - c.rolling(20).mean()) / c.rolling(20).std().replace(0, np.nan)
        feat["zscore_50"] = (c - c.rolling(50).mean()) / c.rolling(50).std().replace(0, np.nan)

        # Single concat for all custom features
        df = pd.concat([df, pd.DataFrame(feat, index=df.index)], axis=1)
        return df

    if "token_address" in ohlcv.columns:
        parts = []
        for _, group in ohlcv.groupby("token_address"):
            parts.append(_add_indicators(group))
        result = pd.concat(parts, ignore_index=True)
    else:
        result = _add_indicators(ohlcv)

    return result.reset_index(drop=True)


def compute_onchain_features(
    ohlcv: pd.DataFrame,
    sm_netflows: pd.DataFrame,
    flow_intel: pd.DataFrame,
    indicators: pd.DataFrame,
) -> pd.DataFrame:
    """Merge on-chain signals into the OHLCV feature set.

    Joins SM netflows, flow intelligence segments, and Nansen indicators
    as token-level features onto the latest OHLCV row per token.
    """
    if ohlcv.empty:
        return ohlcv

    df = ohlcv.copy()

    # --- SM Netflows (token-level) ---
    # Real API fields: net_flow_1h_usd, net_flow_24h_usd, net_flow_7d_usd, net_flow_30d_usd
    if not sm_netflows.empty:
        sm_feature_cols = [
            c for c in sm_netflows.columns
            if c.startswith("net_flow_") or c == "trader_count"
        ]
        sm_cols = ["token_address"] + sm_feature_cols
        sm_cols = [c for c in sm_cols if c in sm_netflows.columns]

        sm = sm_netflows[sm_cols].drop_duplicates(subset="token_address", keep="first")
        # Prefix columns for clarity
        sm = sm.rename(columns={
            c: f"sm_{c}" for c in sm_feature_cols
        })
        df = df.merge(sm, on="token_address", how="left")
        logger.info(f"Merged SM netflows for {len(sm)} tokens ({len(sm_feature_cols)} features)")

    # --- Flow Intelligence (flat per-token record from API) ---
    # Real API: flat dict with public_figure_net_flow_usd, whale_net_flow_usd, etc.
    if not flow_intel.empty:
        fi_feature_cols = [
            c for c in flow_intel.columns
            if c not in ("token_address", "chain") and (
                "net_flow" in c or "avg_flow" in c or "wallet_count" in c
            )
        ]
        if fi_feature_cols:
            fi = flow_intel[["token_address"] + fi_feature_cols].drop_duplicates(
                subset="token_address", keep="first"
            )
            fi = fi.rename(columns={c: f"fi_{c}" for c in fi_feature_cols})
            df = df.merge(fi, on="token_address", how="left")
            logger.info(f"Merged flow intelligence: {len(fi_feature_cols)} features")

    # --- Nansen Indicators (pivot indicator_type → columns) ---
    # Real API: indicator_type, category, score, signal, signal_percentile
    ind_type_col = None
    if not indicators.empty:
        if "indicator_type" in indicators.columns:
            ind_type_col = "indicator_type"
        elif "name" in indicators.columns:
            ind_type_col = "name"

    if ind_type_col:
        # Use signal_percentile as the numeric feature
        if "signal_percentile" in indicators.columns:
            ind_pivot = indicators.pivot_table(
                index="token_address",
                columns=ind_type_col,
                values="signal_percentile",
                aggfunc="first",
            ).reset_index()
            ind_pivot.columns = [
                f"nind_{c.lower().replace('-', '_').replace(' ', '_')}"
                if c != "token_address"
                else c
                for c in ind_pivot.columns
            ]
            df = df.merge(ind_pivot, on="token_address", how="left")
            logger.info(
                f"Merged Nansen indicators: {len(ind_pivot.columns) - 1} features"
            )

        # Also encode score as ordinal
        if "score" in indicators.columns:
            score_map = {
                "low": 0, "medium": 1, "high": 2,
                "bearish": 0, "neutral": 1, "bullish": 2,
            }
            ind_score = indicators.copy()
            ind_score["score_ord"] = ind_score["score"].map(score_map)
            score_pivot = ind_score.pivot_table(
                index="token_address",
                columns=ind_type_col,
                values="score_ord",
                aggfunc="first",
            ).reset_index()
            score_pivot.columns = [
                f"nscore_{c.lower().replace('-', '_').replace(' ', '_')}"
                if c != "token_address"
                else c
                for c in score_pivot.columns
            ]
            df = df.merge(score_pivot, on="token_address", how="left")

    return df


def compute_historical_onchain_features(
    ohlcv: pd.DataFrame,
    tgm_flows: pd.DataFrame | None = None,
    sm_holdings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge HISTORICAL time-series on-chain data onto OHLCV candles.

    Unlike snapshot features, these vary over time and can actually predict.
    Daily on-chain data is forward-filled onto 4h candles via asof merge.
    """
    if ohlcv.empty:
        return ohlcv

    df = ohlcv.copy()
    if "timestamp" in df.columns:
        df["date"] = pd.to_datetime(df["timestamp"]).dt.date.astype(str)

    n_features_before = len(df.columns)

    # --- TGM Flows: daily holders, inflows, outflows per token ---
    if tgm_flows is not None and not tgm_flows.empty:
        fl = tgm_flows.copy()
        # Map symbol to token_address from our OHLCV
        sym_to_addr = df[["symbol", "token_address"]].drop_duplicates().set_index("symbol")["token_address"]

        if "symbol" in fl.columns and "token_address" not in fl.columns:
            fl["token_address"] = fl["symbol"].map(sym_to_addr)

        flow_features = ["holders_count", "total_inflows_count", "total_outflows_count",
                         "value_usd", "token_amount"]
        flow_cols = [c for c in flow_features if c in fl.columns]

        if flow_cols and "token_address" in fl.columns:
            fl_agg = fl[["date", "token_address"] + flow_cols].copy()
            fl_agg = fl_agg.rename(columns={c: f"tflow_{c}" for c in flow_cols})

            # Compute derived features: net_flow, flow_ratio, holder_change
            if "tflow_total_inflows_count" in fl_agg.columns and "tflow_total_outflows_count" in fl_agg.columns:
                fl_agg["tflow_net_flow"] = (
                    fl_agg["tflow_total_inflows_count"].fillna(0) +
                    fl_agg["tflow_total_outflows_count"].fillna(0)  # outflows already negative
                )

            # Rolling features per token
            derived_parts = []
            for addr, grp in fl_agg.groupby("token_address"):
                grp = grp.sort_values("date").copy()
                if "tflow_holders_count" in grp.columns:
                    grp["tflow_holders_change_1d"] = grp["tflow_holders_count"].diff(1)
                    grp["tflow_holders_change_7d"] = grp["tflow_holders_count"].diff(7)
                if "tflow_value_usd" in grp.columns:
                    grp["tflow_value_pct_change_1d"] = grp["tflow_value_usd"].pct_change(1)
                    grp["tflow_value_pct_change_7d"] = grp["tflow_value_usd"].pct_change(7)
                    grp["tflow_value_sma_7d"] = grp["tflow_value_usd"].rolling(7).mean()
                if "tflow_net_flow" in grp.columns:
                    grp["tflow_net_flow_sma_7d"] = grp["tflow_net_flow"].rolling(7).mean()
                    grp["tflow_net_flow_cumsum_7d"] = grp["tflow_net_flow"].rolling(7).sum()
                derived_parts.append(grp)

            if derived_parts:
                fl_agg = pd.concat(derived_parts, ignore_index=True)

            df = df.merge(fl_agg, on=["date", "token_address"], how="left")
            new_cols = len(df.columns) - n_features_before
            logger.info(f"Merged TGM flows time series: {new_cols} features")
            n_features_before = len(df.columns)

    # --- SM Historical Holdings: daily SM balance snapshots per token ---
    if sm_holdings is not None and not sm_holdings.empty:
        hh = sm_holdings.copy()

        # Normalize token_symbol to match our symbol column
        if "token_symbol" in hh.columns:
            # Map symbol → token_address
            sym_to_addr = df[["symbol", "token_address"]].drop_duplicates().set_index("symbol")["token_address"]
            hh["token_address"] = hh["token_symbol"].str.lstrip("$").map(sym_to_addr)

        hold_features = ["value_usd", "balance", "balance_24h_percent_change",
                         "holders_count", "share_of_holdings_percent"]
        hold_cols = [c for c in hold_features if c in hh.columns]

        if hold_cols and "token_address" in hh.columns:
            hh_agg = hh[["date", "token_address"] + hold_cols].copy()
            hh_agg = hh_agg.rename(columns={c: f"smh_{c}" for c in hold_cols})

            # Rolling features per token
            derived_parts = []
            for addr, grp in hh_agg.groupby("token_address"):
                grp = grp.sort_values("date").copy()
                if "smh_value_usd" in grp.columns:
                    grp["smh_value_pct_change_1d"] = grp["smh_value_usd"].pct_change(1)
                    grp["smh_value_pct_change_7d"] = grp["smh_value_usd"].pct_change(7)
                    grp["smh_value_sma_7d"] = grp["smh_value_usd"].rolling(7).mean()
                    grp["smh_value_vs_sma7"] = (
                        grp["smh_value_usd"] / grp["smh_value_sma_7d"].replace(0, np.nan) - 1
                    )
                if "smh_holders_count" in grp.columns:
                    grp["smh_holders_change_1d"] = grp["smh_holders_count"].diff(1)
                    grp["smh_holders_change_7d"] = grp["smh_holders_count"].diff(7)
                if "smh_balance_24h_percent_change" in grp.columns:
                    grp["smh_balance_change_sma_7d"] = (
                        grp["smh_balance_24h_percent_change"].rolling(7).mean()
                    )
                derived_parts.append(grp)

            if derived_parts:
                hh_agg = pd.concat(derived_parts, ignore_index=True)

            df = df.merge(hh_agg, on=["date", "token_address"], how="left")
            new_cols = len(df.columns) - n_features_before
            logger.info(f"Merged SM historical holdings time series: {new_cols} features")

    # Drop the temporary date column
    if "date" in df.columns and "date" not in ohlcv.columns:
        df = df.drop(columns=["date"])

    return df


def _triple_barrier_label(
    close: pd.Series,
    take_profit: float,
    stop_loss: float,
    max_hold: int,
    vol: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Apply the Triple Barrier Method to a single token's close prices.

    For each bar, look forward up to `max_hold` bars. The first barrier
    touched determines the label:
      +1  upper barrier (take-profit) hit first
      -1  lower barrier (stop-loss) hit first
       0  vertical barrier (max hold) reached — label by sign of return at expiry

    If vol is provided, barriers are scaled: tp = take_profit * vol, sl = stop_loss * vol.

    Returns (labels, forward_returns, barrier_hit) Series aligned to input index.
    """
    n = len(close)
    labels = pd.Series(np.nan, index=close.index, dtype=float)
    fwd_returns = pd.Series(np.nan, index=close.index, dtype=float)
    barrier_hit = pd.Series("", index=close.index, dtype=str)

    close_arr = close.values
    vol_arr = vol.values if vol is not None else None

    for i in range(n - 1):
        entry = close_arr[i]
        if entry <= 0 or np.isnan(entry):
            continue

        # Dynamic barriers scaled by recent volatility
        if vol_arr is not None and not np.isnan(vol_arr[i]) and vol_arr[i] > 0:
            tp = take_profit * vol_arr[i]
            sl = stop_loss * vol_arr[i]
        else:
            tp = take_profit
            sl = stop_loss

        upper = entry * (1 + tp)
        lower = entry * (1 - sl)
        horizon = min(i + max_hold, n - 1)

        hit = "vertical"
        label = 0
        exit_price = close_arr[horizon]

        # Scan forward for barrier touches
        for j in range(i + 1, horizon + 1):
            price = close_arr[j]
            if np.isnan(price):
                continue

            # Check upper barrier first (take profit)
            if price >= upper:
                hit = "take_profit"
                exit_price = price
                label = 1
                break

            # Check lower barrier (stop loss)
            if price <= lower:
                hit = "stop_loss"
                exit_price = price
                label = -1
                break

        # Vertical barrier: label by return at expiry
        # Dead zone: if |return| < 1%, not a clear signal → hold
        if hit == "vertical":
            ret = (exit_price - entry) / entry
            if ret > 0.01:
                label = 1
            elif ret < -0.01:
                label = -1
            else:
                label = 0

        fwd_returns.iloc[i] = (exit_price - entry) / entry
        labels.iloc[i] = label
        barrier_hit.iloc[i] = hit

    return labels, fwd_returns, barrier_hit


def generate_labels(
    df: pd.DataFrame, config: StrategyConfig | None = None
) -> pd.DataFrame:
    """Label data using the Triple Barrier Method (López de Prado).

    Three barriers form a box around each entry point:
      Upper: take-profit at +tb_take_profit%
      Lower: stop-loss at -tb_stop_loss%
      Vertical: max holding period of tb_max_hold_periods candles

    Whichever barrier is hit first determines the label.
    If tb_vol_window > 0, barriers are scaled by rolling volatility.
    """
    cfg = config or DEFAULT_CONFIG
    tp = cfg.tb_take_profit
    sl = cfg.tb_stop_loss
    max_hold = cfg.tb_max_hold_periods
    vol_window = cfg.tb_vol_window

    logger.info(
        f"Triple Barrier: TP={tp:.1%}, SL={sl:.1%}, "
        f"max_hold={max_hold} candles, vol_window={vol_window}"
    )

    def _label_group(group: pd.DataFrame) -> pd.DataFrame:
        group = group.sort_values("timestamp").copy()

        # Optional: compute rolling volatility for dynamic barriers
        vol = None
        if vol_window > 0:
            vol = group["close"].pct_change().rolling(vol_window).std()
            # Normalize: barriers become multiples of vol
            # e.g. tp=0.04 with vol=0.02 → actual barrier = 0.04 * (vol/median_vol)
            # But simpler: just use raw vol as barrier width scaler
            # Skip dynamic for now — pass vol=None to use fixed barriers
            # To enable: uncomment below
            # vol = vol  # barriers = tp * vol_ratio where vol_ratio = vol / vol.median()

        labels, fwd_returns, barrier_hit = _triple_barrier_label(
            group["close"], tp, sl, max_hold, vol=None
        )
        group["label"] = labels
        group["forward_return"] = fwd_returns
        group["barrier_hit"] = barrier_hit
        return group

    if "token_address" in df.columns:
        parts = []
        for _, group in df.groupby("token_address"):
            parts.append(_label_group(group))
        df = pd.concat(parts, ignore_index=True)
    else:
        df = _label_group(df)

    # Log barrier hit distribution
    if "barrier_hit" in df.columns:
        hits = df["barrier_hit"].value_counts()
        logger.info(f"Barrier hits: {hits.to_dict()}")

    return df.reset_index(drop=True)


def build_feature_matrix(
    ohlcv: pd.DataFrame,
    sm_netflows: pd.DataFrame | None = None,
    flow_intel: pd.DataFrame | None = None,
    indicators: pd.DataFrame | None = None,
    tgm_flows: pd.DataFrame | None = None,
    sm_holdings: pd.DataFrame | None = None,
    config: StrategyConfig | None = None,
) -> pd.DataFrame:
    """Full feature pipeline: technical → on-chain → historical → labels → validate → save."""
    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING")
    logger.info("=" * 60)

    # Step 1: Technical features
    logger.info("Step 1: Computing technical indicators")
    df = compute_technical_features(ohlcv)
    logger.info(f"  Technical features: {len(df.columns)} columns")

    # Step 2: Snapshot on-chain features (static per token)
    logger.info("Step 2a: Merging snapshot on-chain features")
    df = compute_onchain_features(
        df,
        sm_netflows if sm_netflows is not None else pd.DataFrame(),
        flow_intel if flow_intel is not None else pd.DataFrame(),
        indicators if indicators is not None else pd.DataFrame(),
    )
    logger.info(f"  After snapshot features: {len(df.columns)} columns")

    # Step 2b: Historical time-series on-chain features (vary over time!)
    logger.info("Step 2b: Merging historical on-chain time series")
    df = compute_historical_onchain_features(df, tgm_flows, sm_holdings)
    logger.info(f"  After historical features: {len(df.columns)} columns")

    # Step 3: Labels
    logger.info("Step 3: Generating labels")
    df = generate_labels(df, config)
    labeled = df["label"].notna() & df["forward_return"].notna()
    logger.info(
        f"  Labeled rows: {labeled.sum()} / {len(df)} "
        f"({labeled.mean():.1%})"
    )

    # Step 4: Validation checkpoint
    logger.info("Step 4: Validating feature matrix")
    feature_cols = [
        c for c in df.columns
        if c not in (
            "timestamp", "date", "token_address", "chain", "symbol",
            "label", "forward_return", "barrier_hit",
        )
    ]
    report = check_features_sanity(df[feature_cols], label="feature_matrix")

    # Step 5: Save
    path = PROCESSED_DIR / "features.parquet"
    df.to_parquet(path, index=False)
    logger.info(f"  Saved feature matrix to {path}")
    logger.info(f"  Shape: {df.shape}")

    return df
