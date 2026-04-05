"""Data collection: fetch from Nansen API → validate → store as Parquet."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from loguru import logger

from nsn.client import NansenClient, NansenAPIError
from nsn.config import DEFAULT_CONFIG, RAW_DIR, StrategyConfig
from nsn.validation import check_ohlcv_sanity


class DataCollector:
    """Orchestrates data collection from Nansen API."""

    def __init__(
        self, client: NansenClient | None = None, config: StrategyConfig | None = None
    ):
        self.client = client or NansenClient()
        self.config = config or DEFAULT_CONFIG

    # --- Step 1: Discover token universe ---

    def discover_universe(self) -> pd.DataFrame:
        """Fetch top tokens from screener, filter by liquidity/age, return universe."""
        logger.info(
            f"Discovering universe on {self.config.chains} "
            f"(max {self.config.max_universe_size} tokens)"
        )

        all_tokens = []
        for chain in self.config.chains:
            raw = self.client.token_screener(
                chains=[chain],
                timeframe="24h",
                sort_field="volume",
                sort_dir="DESC",
                per_page=min(self.config.max_universe_size * 2, 100),
                filters={
                    "liquidity": {"min": self.config.min_liquidity_usd},
                    "token_age_days": {"min": self.config.min_token_age_days},
                    "include_stablecoins": False,
                },
            )
            logger.info(f"  {chain}: got {len(raw)} tokens from screener")
            all_tokens.extend(raw)

        if not all_tokens:
            logger.error("Token screener returned 0 tokens")
            return pd.DataFrame()

        # Normalize response fields
        rows = []
        for t in all_tokens:
            rows.append({
                "token_address": t.get("token_address", ""),
                "token_symbol": t.get("token_symbol", ""),
                "chain": t.get("chain", ""),
                "price": t.get("price_usd"),
                "market_cap": t.get("market_cap_usd"),
                "liquidity": t.get("liquidity"),
                "volume_24h": t.get("volume"),
                "token_age_days": t.get("token_age_days"),
                "price_change": t.get("price_change"),
                "netflow": t.get("netflow"),
            })

        df = pd.DataFrame(rows)
        df = df[df["token_address"].astype(bool)]  # drop empty addresses
        df = df.drop_duplicates(subset=["token_address", "chain"], keep="first")
        df = df.head(self.config.max_universe_size)

        logger.info(f"Universe: {len(df)} tokens after filtering")

        # Checkpoint: save universe
        path = RAW_DIR / "universe.parquet"
        df.to_parquet(path, index=False)
        logger.info(f"Saved universe to {path}")

        return df

    # --- Step 2: Fetch OHLCV for each token ---

    def fetch_ohlcv(self, chain: str, token_address: str, symbol: str = "") -> pd.DataFrame:
        """Fetch OHLCV candles for a token."""
        label = symbol or token_address[:10]
        logger.info(f"Fetching OHLCV for {label} on {chain}")

        end = datetime.utcnow()
        start = end - timedelta(days=self.config.history_days)

        try:
            raw = self.client.ohlcv(
                chain=chain,
                token_address=token_address,
                timeframe=self.config.ohlcv_timeframe,
                date_from=start.strftime("%Y-%m-%d"),
                date_to=end.strftime("%Y-%m-%d"),
            )
        except NansenAPIError as e:
            logger.warning(f"OHLCV error for {label}: {e}")
            return pd.DataFrame()

        if not raw:
            logger.warning(f"No OHLCV data for {label}")
            return pd.DataFrame()

        # Normalize: API returns interval_start, market_cap as nested obj
        candles = []
        for c in raw:
            mc = c.get("market_cap")
            mc_close = mc.get("close") if isinstance(mc, dict) else mc
            candles.append({
                "timestamp": c.get("interval_start"),
                "open": c.get("open"),
                "high": c.get("high"),
                "low": c.get("low"),
                "close": c.get("close"),
                "volume": c.get("volume"),
                "volume_usd": c.get("volume_usd"),
                "market_cap": mc_close,
            })

        df = pd.DataFrame(candles)
        # Parse timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        # Drop rows with null prices
        df = df.dropna(subset=["close"])
        # Drop rows with zero/negative prices
        df = df[df["close"] > 0]

        df = check_ohlcv_sanity(df, label=label)
        return df

    # --- Step 3: Fetch SM netflows ---

    def fetch_sm_netflows(self) -> pd.DataFrame:
        """Fetch smart money netflows across universe."""
        logger.info("Fetching smart money netflows")

        all_flows = []
        for chain in self.config.chains:
            try:
                raw = self.client.sm_netflows(
                    chains=[chain],
                    per_page=min(self.config.max_universe_size * 2, 100),
                )
                all_flows.extend(raw)
            except NansenAPIError as e:
                logger.warning(f"SM netflows error for {chain}: {e}")

        if not all_flows:
            return pd.DataFrame()

        # Response has: token_address, token_symbol, chain,
        # net_flow_1h_usd, net_flow_24h_usd, net_flow_7d_usd, net_flow_30d_usd,
        # trader_count, market_cap_usd
        rows = []
        for f in all_flows:
            rows.append({
                "token_address": f.get("token_address", ""),
                "token_symbol": f.get("token_symbol", ""),
                "chain": f.get("chain", ""),
                "net_flow_1h_usd": f.get("net_flow_1h_usd"),
                "net_flow_24h_usd": f.get("net_flow_24h_usd"),
                "net_flow_7d_usd": f.get("net_flow_7d_usd"),
                "net_flow_30d_usd": f.get("net_flow_30d_usd"),
                "trader_count": f.get("trader_count"),
                "market_cap_usd": f.get("market_cap_usd"),
                "token_age_days": f.get("token_age_days"),
            })

        df = pd.DataFrame(rows)
        logger.info(f"SM netflows: {len(df)} tokens")
        return df

    # --- Step 4: Fetch flow intelligence per token ---

    def fetch_flow_intelligence(
        self, chain: str, token_address: str, symbol: str = ""
    ) -> dict:
        """Fetch flow intelligence for a token. Returns flat dict of segment flows."""
        label = symbol or token_address[:10]
        try:
            raw = self.client.flow_intelligence(
                chain=chain,
                token_address=token_address,
                timeframe="1d",
            )
        except NansenAPIError as e:
            logger.debug(f"Flow intel error for {label}: {e}")
            return {}

        # Response is a list with one flat record containing all segments
        if raw and isinstance(raw, list) and len(raw) > 0:
            return raw[0]  # flat dict with public_figure_net_flow_usd, whale_net_flow_usd, etc.
        elif isinstance(raw, dict):
            return raw
        return {}

    # --- Step 5: Fetch Nansen indicators per token ---

    def fetch_indicators(
        self, chain: str, token_address: str, symbol: str = ""
    ) -> list[dict]:
        """Fetch Nansen indicators. Returns list of indicator dicts."""
        label = symbol or token_address[:10]
        try:
            raw = self.client.indicators(chain=chain, token_address=token_address)
        except NansenAPIError as e:
            logger.debug(f"Indicators error for {label}: {e}")
            return []

        # Response: {risk_indicators: [...], reward_indicators: [...]}
        indicators = []
        for cat in ("risk_indicators", "reward_indicators"):
            category = "risk" if "risk" in cat else "reward"
            for ind in raw.get(cat, []):
                indicators.append({
                    "indicator_type": ind.get("indicator_type", ""),
                    "category": category,
                    "score": ind.get("score"),
                    "signal": ind.get("signal"),
                    "signal_percentile": ind.get("signal_percentile"),
                })
        return indicators

    # --- Full collection pipeline ---

    def collect_all(self) -> dict[str, pd.DataFrame]:
        """Run full data collection pipeline with checkpoints."""
        results: dict[str, pd.DataFrame] = {}

        # Checkpoint 1: Universe discovery
        logger.info("=" * 60)
        logger.info("CHECKPOINT 1: Discovering token universe")
        logger.info("=" * 60)
        universe = self.discover_universe()
        if universe.empty:
            logger.error("Empty universe — aborting collection")
            return results
        results["universe"] = universe
        logger.info(f"  Universe: {len(universe)} tokens")

        # Checkpoint 2: OHLCV for each token
        logger.info("=" * 60)
        logger.info("CHECKPOINT 2: Fetching OHLCV data")
        logger.info("=" * 60)
        ohlcv_frames = {}
        for _, row in universe.iterrows():
            addr = row["token_address"]
            chain = row["chain"]
            sym = row.get("token_symbol", addr[:10])
            df = self.fetch_ohlcv(chain, addr, symbol=sym)
            if not df.empty:
                df["token_address"] = addr
                df["chain"] = chain
                df["symbol"] = sym
                ohlcv_frames[addr] = df

        if ohlcv_frames:
            all_ohlcv = pd.concat(ohlcv_frames.values(), ignore_index=True)
            all_ohlcv.to_parquet(RAW_DIR / "ohlcv.parquet", index=False)
            results["ohlcv"] = all_ohlcv
            logger.info(
                f"  OHLCV: {len(all_ohlcv)} candles across {len(ohlcv_frames)} tokens"
            )
        else:
            logger.warning("  No OHLCV data collected")

        # Checkpoint 3: Smart money netflows
        logger.info("=" * 60)
        logger.info("CHECKPOINT 3: Fetching smart money netflows")
        logger.info("=" * 60)
        sm_flows = self.fetch_sm_netflows()
        if not sm_flows.empty:
            sm_flows.to_parquet(RAW_DIR / "sm_netflows.parquet", index=False)
            results["sm_netflows"] = sm_flows
            logger.info(f"  SM netflows: {len(sm_flows)} entries")
        else:
            logger.warning("  No SM netflow data")

        # Checkpoint 4: Flow intelligence + indicators per token
        logger.info("=" * 60)
        logger.info("CHECKPOINT 4: Fetching flow intelligence & indicators")
        logger.info("=" * 60)
        flow_intel_rows = []
        indicator_rows = []

        for _, row in universe.iterrows():
            addr = row["token_address"]
            chain = row["chain"]
            sym = row.get("token_symbol", addr[:10])

            # Flow intelligence — flat record per token
            fi = self.fetch_flow_intelligence(chain, addr, symbol=sym)
            if fi:
                fi["token_address"] = addr
                fi["chain"] = chain
                flow_intel_rows.append(fi)

            # Indicators — list of dicts per token
            inds = self.fetch_indicators(chain, addr, symbol=sym)
            for ind in inds:
                ind["token_address"] = addr
                ind["chain"] = chain
                indicator_rows.append(ind)

        if flow_intel_rows:
            all_fi = pd.DataFrame(flow_intel_rows)
            all_fi.to_parquet(RAW_DIR / "flow_intelligence.parquet", index=False)
            results["flow_intelligence"] = all_fi
            logger.info(f"  Flow intelligence: {len(all_fi)} token entries")

        if indicator_rows:
            all_ind = pd.DataFrame(indicator_rows)
            all_ind.to_parquet(RAW_DIR / "indicators.parquet", index=False)
            results["indicators"] = all_ind
            logger.info(f"  Indicators: {len(all_ind)} entries")

        # Final summary
        logger.info("=" * 60)
        logger.info("COLLECTION COMPLETE")
        logger.info(f"  API calls made: {self.client.request_count}")
        logger.info(f"  Datasets: {list(results.keys())}")
        logger.info(f"  Raw data saved to: {RAW_DIR}")
        logger.info("=" * 60)

        return results
