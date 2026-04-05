"""Free public data sources for OHLCV (CoinGecko) to supplement Nansen signals."""

from __future__ import annotations

import time

import pandas as pd
from loguru import logger
from pycoingecko import CoinGeckoAPI

from nsn.config import RAW_DIR

# Top tokens with CoinGecko IDs — tradeable on Solana/Base DEXs
UNIVERSE = [
    {"cg_id": "bitcoin", "symbol": "BTC", "chain": "base",
     "address": "0xcbB7C0000aB88B473b1f5aFd9ef808440eed33Bf"},
    {"cg_id": "ethereum", "symbol": "ETH", "chain": "base",
     "address": "0x4200000000000000000000000000000000000006"},
    {"cg_id": "solana", "symbol": "SOL", "chain": "solana",
     "address": "So11111111111111111111111111111111111111112"},
    {"cg_id": "uniswap", "symbol": "UNI", "chain": "base",
     "address": "0xc3De830EA07524a0761646a6a4e4be0e114a3C83"},
    {"cg_id": "aave", "symbol": "AAVE", "chain": "base",
     "address": "0x63706e401c06ac8513145b7687A14804d17f814b"},
    {"cg_id": "chainlink", "symbol": "LINK", "chain": "base",
     "address": "0xE8c0dc8C004E06fB21dE8651e9404CF11CC648c5"},
    {"cg_id": "render-token", "symbol": "RENDER", "chain": "solana",
     "address": "rndrizKT3MK1iimdxRdWabcF7Zg7AR5T4nud4EkHBof"},
    {"cg_id": "jupiter-exchange-solana", "symbol": "JUP", "chain": "solana",
     "address": "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN"},
    {"cg_id": "bonk", "symbol": "BONK", "chain": "solana",
     "address": "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263"},
    {"cg_id": "dogwifcoin", "symbol": "WIF", "chain": "solana",
     "address": "EKpQGSJtjMFqKZ9KQanSqYXRcF8fBopzLHYxdM65zcjm"},
]


def fetch_coingecko_ohlcv(
    days: int = 90,
    tokens: list[dict] | None = None,
) -> pd.DataFrame:
    """Fetch OHLCV from CoinGecko free API.

    Uses market_chart endpoint (hourly for <=90d) and resamples to 4h candles.
    CoinGecko free tier: ~10-30 calls/min.
    """
    cg = CoinGeckoAPI()
    token_list = tokens or UNIVERSE
    # CoinGecko returns hourly data for 2-90 days, which we resample to 4h
    cg_days = min(days, 90)
    all_frames = []

    logger.info(f"Fetching OHLCV from CoinGecko for {len(token_list)} tokens ({cg_days}d)")

    for token in token_list:
        cg_id = token["cg_id"]
        symbol = token["symbol"]
        try:
            # market_chart returns: prices, market_caps, total_volumes
            # For 2-90 days: hourly granularity
            chart = cg.get_coin_market_chart_by_id(
                id=cg_id, vs_currency="usd", days=cg_days
            )

            if not chart or "prices" not in chart:
                logger.warning(f"  {symbol}: no market chart data")
                continue

            # Build price series (hourly)
            prices = pd.DataFrame(chart["prices"], columns=["ts_ms", "price"])
            prices["timestamp"] = pd.to_datetime(prices["ts_ms"], unit="ms", utc=True)

            volumes = pd.DataFrame(chart["total_volumes"], columns=["ts_ms", "volume"])
            volumes["timestamp"] = pd.to_datetime(volumes["ts_ms"], unit="ms", utc=True)

            mcaps = pd.DataFrame(chart["market_caps"], columns=["ts_ms", "market_cap"])
            mcaps["timestamp"] = pd.to_datetime(mcaps["ts_ms"], unit="ms", utc=True)

            # Merge
            df = prices[["timestamp", "price"]].merge(
                volumes[["timestamp", "volume"]], on="timestamp", how="left"
            ).merge(
                mcaps[["timestamp", "market_cap"]], on="timestamp", how="left"
            )
            df = df.set_index("timestamp").sort_index()

            # Resample to 4h OHLCV candles
            ohlcv = df["price"].resample("4h").ohlc()
            ohlcv.columns = ["open", "high", "low", "close"]
            ohlcv["volume"] = df["volume"].resample("4h").sum()
            ohlcv["volume_usd"] = ohlcv["volume"]
            ohlcv["market_cap"] = df["market_cap"].resample("4h").last()

            # Drop incomplete candles
            ohlcv = ohlcv.dropna(subset=["close"])
            ohlcv = ohlcv.reset_index()

            ohlcv["token_address"] = token["address"]
            ohlcv["chain"] = token["chain"]
            ohlcv["symbol"] = symbol

            all_frames.append(ohlcv)
            logger.info(
                f"  {symbol}: {len(ohlcv)} candles "
                f"({ohlcv['timestamp'].min().date()} → {ohlcv['timestamp'].max().date()})"
            )

            time.sleep(1.5)  # Rate limit

        except Exception as e:
            logger.warning(f"  {symbol}: error — {e}")
            time.sleep(2)

    if not all_frames:
        logger.error("No OHLCV data fetched from CoinGecko")
        return pd.DataFrame()

    result = pd.concat(all_frames, ignore_index=True)

    # Save
    path = RAW_DIR / "ohlcv.parquet"
    result.to_parquet(path, index=False)
    logger.info(f"Saved {len(result)} candles across {len(all_frames)} tokens to {path}")

    # Save universe of tokens that had data
    successful_symbols = {f["symbol"].iloc[0] for f in all_frames if not f.empty}
    uni_df = pd.DataFrame([
        {
            "token_address": t["address"],
            "token_symbol": t["symbol"],
            "chain": t["chain"],
            "cg_id": t["cg_id"],
        }
        for t in token_list
        if t["symbol"] in successful_symbols
    ])
    uni_df.to_parquet(RAW_DIR / "universe.parquet", index=False)

    return result
