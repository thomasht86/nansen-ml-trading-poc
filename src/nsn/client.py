"""Nansen API client with retry, rate-limit handling, and response validation."""

from __future__ import annotations

import time
from typing import Any

import httpx
from loguru import logger

from nsn.config import NANSEN_BASE_URL, get_api_key


class NansenAPIError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class NansenClient:
    """Thin wrapper around the Nansen REST API."""

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self._api_key = api_key or get_api_key()
        self._client = httpx.Client(
            base_url=NANSEN_BASE_URL,
            headers={
                "Content-Type": "application/json",
                "apikey": self._api_key,
            },
            timeout=timeout,
        )
        self._request_count = 0

    def _post(
        self, path: str, body: dict[str, Any], max_retries: int = 3
    ) -> dict[str, Any]:
        """POST with retry on 429/5xx."""
        for attempt in range(max_retries):
            try:
                resp = self._client.post(path, json=body)
                self._request_count += 1
            except httpx.TimeoutException:
                logger.warning(f"Timeout on {path} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                continue

            if resp.status_code == 200:
                return resp.json()

            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
                logger.warning(f"Rate limited on {path}, waiting {wait}s")
                time.sleep(wait)
                continue

            if resp.status_code >= 500:
                logger.warning(
                    f"Server error {resp.status_code} on {path} (attempt {attempt + 1})"
                )
                time.sleep(2 ** attempt)
                continue

            raise NansenAPIError(resp.status_code, resp.text[:500])

        raise NansenAPIError(429, f"Exhausted retries on {path}")

    # --- Token Screener ---
    # Sorting: order_by: [{"field": "volume", "direction": "DESC"}]
    # Pagination: pagination: {"page": 1, "per_page": 50}
    # Requires: timeframe

    def token_screener(
        self,
        chains: list[str],
        timeframe: str = "24h",
        sort_field: str = "volume",
        sort_dir: str = "DESC",
        per_page: int = 50,
        filters: dict | None = None,
    ) -> list[dict]:
        body: dict[str, Any] = {
            "chains": chains,
            "timeframe": timeframe,
            "order_by": [{"field": sort_field, "direction": sort_dir}],
            "pagination": {"page": 1, "per_page": per_page},
        }
        if filters:
            body["filters"] = filters
        data = self._post("/token-screener", body)
        return data.get("data", [])

    # --- OHLCV ---
    # date: {"from": "2025-01-01", "to": "2025-03-01"}
    # Response candles: interval_start, open, high, low, close, volume, volume_usd, market_cap

    def ohlcv(
        self,
        chain: str,
        token_address: str,
        timeframe: str = "4h",
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:
        body: dict[str, Any] = {
            "chain": chain,
            "token_address": token_address,
            "timeframe": timeframe,
        }
        if date_from or date_to:
            date_obj: dict[str, str] = {}
            if date_from:
                date_obj["from"] = date_from
            if date_to:
                date_obj["to"] = date_to
            body["date"] = date_obj
        data = self._post("/tgm/token-ohlcv", body)
        return data.get("data", [])

    # --- Smart Money Netflows ---
    # order_by: [{"field": "net_flow_24h_usd", "direction": "DESC"}]
    # Response: net_flow_1h_usd, net_flow_24h_usd, net_flow_7d_usd, net_flow_30d_usd

    def sm_netflows(
        self,
        chains: list[str],
        sort_field: str = "net_flow_24h_usd",
        sort_dir: str = "DESC",
        per_page: int = 50,
        sm_labels: list[str] | None = None,
    ) -> list[dict]:
        body: dict[str, Any] = {
            "chains": chains,
            "order_by": [{"field": sort_field, "direction": sort_dir}],
            "pagination": {"page": 1, "per_page": per_page},
        }
        if sm_labels:
            body["filters"] = {"include_smart_money_labels": sm_labels}
        data = self._post("/smart-money/netflow", body)
        return data.get("data", [])

    # --- Flow Intelligence ---
    # Flat response: public_figure_net_flow_usd, whale_net_flow_usd, etc.
    # Timeframe enum: "5m", "1h", "6h", "12h", "1d", "7d"

    def flow_intelligence(
        self,
        chain: str,
        token_address: str,
        timeframe: str = "1d",
    ) -> list[dict]:
        body: dict[str, Any] = {
            "chain": chain,
            "token_address": token_address,
            "timeframe": timeframe,
        }
        data = self._post("/tgm/flow-intelligence", body)
        return data.get("data", [])

    # --- Nansen Indicators ---
    # Response: risk_indicators, reward_indicators arrays
    # Each: indicator_type, score, signal, signal_percentile, last_trigger_on

    def indicators(self, chain: str, token_address: str) -> dict:
        body = {"chain": chain, "token_address": token_address}
        return self._post("/tgm/indicators", body)

    # --- Token Information ---

    def token_info(self, chain: str, token_address: str) -> dict:
        body = {"chain": chain, "token_address": token_address}
        data = self._post("/tgm/token-information", body)
        return data.get("data", data)

    # --- Holders ---

    def holders(
        self,
        chain: str,
        token_address: str,
        label_type: str = "all_holders",
        per_page: int = 20,
    ) -> list[dict]:
        body: dict[str, Any] = {
            "chain": chain,
            "token_address": token_address,
            "label_type": label_type,
            "pagination": {"page": 1, "per_page": per_page},
        }
        data = self._post("/tgm/holders", body)
        return data.get("data", [])

    # --- SM DEX Trades ---

    def sm_dex_trades(self, chains: list[str], per_page: int = 50) -> list[dict]:
        body: dict[str, Any] = {
            "chains": chains,
            "pagination": {"page": 1, "per_page": per_page},
        }
        data = self._post("/smart-money/dex-trades", body)
        return data.get("data", [])

    # --- SM Holdings ---

    def sm_holdings(
        self,
        chains: list[str],
        sort_field: str = "value_usd",
        sort_dir: str = "DESC",
        per_page: int = 50,
    ) -> list[dict]:
        body: dict[str, Any] = {
            "chains": chains,
            "order_by": [{"field": sort_field, "direction": sort_dir}],
            "pagination": {"page": 1, "per_page": per_page},
        }
        data = self._post("/smart-money/holdings", body)
        return data.get("data", [])

    @property
    def request_count(self) -> int:
        return self._request_count

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
