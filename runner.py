#!/usr/bin/env python3
"""
GitHub Actions 4h dry-run paper-trading runner for three Binance spot strategies.

PAPER TRADING ONLY.
- Uses Binance public market data (https://data-api.binance.vision). No API keys.
- Never places orders. No exchange secrets are read or required.
- Evaluates only fully closed 4h candles (no lookahead).
- Re-running on the same closed candle leaves data/state.json unchanged (idempotent).

Strategies (ported from Freqtrade, indicators reimplemented to match TA-Lib):
  1. TrendBreakout              - 5 pairs,  stake 100, max 3 open,  wallet 1000
  2. TrendBreakoutBTC           - top100,   stake 90,  max 10 open, wallet 1000, BTC_MODE=basic, BTC_EXIT=1
  3. VolatilitySqueezeBreakout  - 4 pairs,  stake 100, max 3 open,  wallet 1000, 4h
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
STATE_PATH = ROOT / "data" / "state.json"
DOCS_DIR = ROOT / "docs"
DATA_JSON = DOCS_DIR / "data.json"
INDEX_HTML = DOCS_DIR / "index.html"
TOP100_PATH = ROOT / "user_data" / "top100_pairs.json"

BINANCE_KLINES = "https://data-api.binance.vision/api/v3/klines"
BINANCE_TICKER = "https://data-api.binance.vision/api/v3/ticker/price"
INTERVAL = "4h"
TF_MS = 4 * 60 * 60 * 1000
KLINE_LIMIT = 1000
FEE = 0.001  # Binance spot 0.10% per side (configs do not override fee)
PKT = timezone(timedelta(hours=5))
STATE_VERSION = 1

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "github-cloud-bots-dryrun/1.0"})


# ---------------------------------------------------------------------------
# Indicators (TA-Lib compatible)
# ---------------------------------------------------------------------------

def ema(values: np.ndarray, period: int) -> np.ndarray:
    """TA-Lib EMA: seeded with SMA of the first `period` values."""
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) < period:
        return out
    out[period - 1] = np.mean(v[:period])
    k = 2.0 / (period + 1.0)
    for i in range(period, len(v)):
        out[i] = (v[i] - out[i - 1]) * k + out[i - 1]
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = len(high)
    tr = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return tr


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """TA-Lib ATR (Wilder). First value at index `period` = mean(TR[1..period])."""
    tr = true_range(high, low, close)
    n = len(high)
    out = np.full(n, np.nan)
    if n <= period:
        return out
    out[period] = np.mean(tr[1 : period + 1])
    for i in range(period + 1, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """TA-Lib ADX (Wilder). First value at index 2*period - 1."""
    n = len(high)
    out = np.full(n, np.nan)
    if n < 2 * period:
        return out
    tr = true_range(high, low, close)
    pdm = np.zeros(n)
    mdm = np.zeros(n)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0) else 0.0

    # Wilder sums seeded at index `period` with sums of bars 1..period
    str_ = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    sm = np.full(n, np.nan)
    str_[period] = np.sum(tr[1 : period + 1])
    sp[period] = np.sum(pdm[1 : period + 1])
    sm[period] = np.sum(mdm[1 : period + 1])
    for i in range(period + 1, n):
        str_[i] = str_[i - 1] - str_[i - 1] / period + tr[i]
        sp[i] = sp[i - 1] - sp[i - 1] / period + pdm[i]
        sm[i] = sm[i - 1] - sm[i - 1] / period + mdm[i]

    dx = np.full(n, np.nan)
    for i in range(period, n):
        if str_[i] == 0:
            dx[i] = 0.0
            continue
        pdi = 100.0 * sp[i] / str_[i]
        mdi = 100.0 * sm[i] / str_[i]
        s = pdi + mdi
        dx[i] = 0.0 if s == 0 else 100.0 * abs(pdi - mdi) / s

    first = 2 * period - 1
    out[first] = np.mean(dx[period : first + 1])
    for i in range(first + 1, n):
        out[i] = (out[i - 1] * (period - 1) + dx[i]) / period
    return out


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------

def _get(url: str, params: dict | None = None, retries: int = 4) -> requests.Response | None:
    delay = 1.0
    last_err = None
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, timeout=20)
            if resp.status_code == 200:
                return resp
            # 400 invalid symbol / delisted: do not retry forever
            if resp.status_code in (400, 404):
                return resp
            if resp.status_code in (418, 429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After")
                sleep_for = float(retry_after) if retry_after and retry_after.isdigit() else delay
                time.sleep(min(sleep_for, 15))
                delay *= 2
                continue
            last_err = f"HTTP {resp.status_code}"
            return resp
        except requests.RequestException as exc:
            last_err = str(exc)
            time.sleep(delay)
            delay *= 2
    print(f"  request failed {url} {params}: {last_err}", file=sys.stderr)
    return None


def pair_to_symbol(pair: str) -> str:
    return pair.replace("/", "").upper()


def fetch_klines(pair: str) -> tuple[str, pd.DataFrame | None, str | None]:
    symbol = pair_to_symbol(pair)
    resp = _get(BINANCE_KLINES, {"symbol": symbol, "interval": INTERVAL, "limit": KLINE_LIMIT})
    if resp is None:
        return pair, None, "network error"
    if resp.status_code != 200:
        msg = ""
        try:
            msg = resp.json().get("msg", "")
        except Exception:
            msg = resp.text[:120]
        return pair, None, f"HTTP {resp.status_code} {msg}".strip()
    try:
        rows = resp.json()
    except Exception:
        return pair, None, "invalid JSON"
    if not isinstance(rows, list) or len(rows) == 0:
        return pair, None, "no candles"
    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
        ],
    )
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    return pair, df, None


def fetch_all(pairs: list[str]) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    ok: dict[str, pd.DataFrame] = {}
    failed: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fetch_klines, p) for p in pairs]
        for fut in as_completed(futs):
            pair, df, err = fut.result()
            if df is None:
                failed[pair] = err or "unknown"
            else:
                ok[pair] = df
    return ok, failed


def fetch_prices(pairs: list[str]) -> dict[str, float]:
    """Latest traded prices for mark-to-market of newly opened trades. Best effort."""
    prices: dict[str, float] = {}
    resp = _get(BINANCE_TICKER)
    if resp is None or resp.status_code != 200:
        return prices
    try:
        rows = resp.json()
    except Exception:
        return prices
    wanted = {pair_to_symbol(p): p for p in pairs}
    if isinstance(rows, list):
        for row in rows:
            sym = row.get("symbol")
            if sym in wanted:
                try:
                    prices[wanted[sym]] = float(row["price"])
                except (KeyError, TypeError, ValueError):
                    pass
    return prices


# ---------------------------------------------------------------------------
# Strategy signals on closed candles
# ---------------------------------------------------------------------------

def add_trend_indicators(df: pd.DataFrame, entry_n: int = 20, exit_n: int = 10) -> pd.DataFrame:
    out = df.copy()
    out["ema200"] = ema(out["close"].to_numpy(), 200)
    out["don_high"] = out["high"].rolling(entry_n).max().shift(1)
    out["don_low"] = out["low"].rolling(exit_n).min().shift(1)
    return out


def btc_filter_frame(btc: pd.DataFrame, exit_n: int = 10) -> pd.DataFrame:
    """BTC_MODE=basic: healthy when BTC close > BTC EMA200. down when BTC close < prior 10-candle low."""
    b = btc[["open_time", "close", "low"]].copy()
    b["ema200"] = ema(b["close"].to_numpy(), 200)
    b["lo"] = b["low"].rolling(exit_n).min().shift(1)
    b["ok"] = (b["close"] > b["ema200"]).astype(int)
    b["down"] = (b["close"] < b["lo"]).astype(int)
    return b[["open_time", "ok", "down"]]


def trend_breakout_signals(df: pd.DataFrame) -> pd.DataFrame:
    d = add_trend_indicators(df)
    d["enter"] = (d["close"] > d["don_high"]) & (d["close"] > d["ema200"]) & (d["volume"] > 0)
    d["exit"] = d["close"] < d["don_low"]
    d["enter"] = d["enter"].fillna(False)
    d["exit"] = d["exit"].fillna(False)
    return d


def trend_breakout_btc_signals(df: pd.DataFrame, btc_f: pd.DataFrame) -> pd.DataFrame:
    d = add_trend_indicators(df)
    d = d.merge(btc_f, on="open_time", how="left")
    d["ok"] = d["ok"].ffill()
    d["down"] = d["down"].ffill()
    # BTC_MODE=basic
    d["enter"] = (
        (d["close"] > d["don_high"])
        & (d["close"] > d["ema200"])
        & (d["ok"] == 1)
    )
    # BTC_EXIT=1
    d["exit"] = (d["close"] < d["don_low"]) | (d["down"] == 1)
    d["enter"] = d["enter"].fillna(False)
    d["exit"] = d["exit"].fillna(False)
    return d


def squeeze_signals(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close = d["close"]
    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    d["bb_mid"] = mid
    d["bb_upper"] = mid + 2.0 * std
    d["bb_lower"] = mid - 2.0 * std

    h = d["high"].to_numpy()
    l = d["low"].to_numpy()
    c = d["close"].to_numpy()
    d["kc_mid"] = ema(c, 20)
    atr20 = atr(h, l, c, 20)
    d["kc_upper"] = d["kc_mid"] + 1.5 * atr20
    d["kc_lower"] = d["kc_mid"] - 1.5 * atr20

    squeeze = (d["bb_upper"] < d["kc_upper"]) & (d["bb_lower"] > d["kc_lower"])
    d["squeeze"] = squeeze.astype(int)
    d["armed"] = d["squeeze"].shift(1).rolling(6).max().fillna(0)

    d["ema200"] = ema(c, 200)
    d["adx"] = adx(h, l, c, 14)
    d["atr"] = atr(h, l, c, 14)
    d["vol_mean"] = d["volume"].shift(1).rolling(20).mean()

    d["enter"] = (
        (d["armed"] >= 1)
        & (d["close"] > d["bb_upper"])
        & (d["close"] > d["ema200"])
        & (d["adx"] > 20)
        & (d["adx"] > d["adx"].shift(1))
        & (d["volume"] > d["vol_mean"] * 1.2)
    )
    d["exit"] = (d["close"] < d["bb_mid"]) & (d["volume"] > 0)
    d["enter"] = d["enter"].fillna(False)
    d["exit"] = d["exit"].fillna(False)
    return d


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def ms_to_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def iso_pkt(dt: datetime) -> str:
    return dt.astimezone(PKT).strftime("%Y-%m-%d %H:%M:%S PKT")


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Bot definitions
# ---------------------------------------------------------------------------

def load_top100() -> list[str]:
    with open(TOP100_PATH, encoding="utf-8") as fh:
        pairs = json.load(fh)
    # config.json blacklist BNB/.* still applies to bot 2
    return [p for p in pairs if not p.startswith("BNB/")]


BOTS = {
    "TrendBreakout": {
        "label": "TrendBreakout",
        "port_note": "was 8080",
        "pairs": ["BTC/USDT", "ETH/USDT", "SOL/USDT", "NEAR/USDT", "TAO/USDT"],
        "stake_amount": 100.0,
        "max_open_trades": 3,
        "wallet": 1000.0,
        "tradable_balance_ratio": 0.99,
        "stoploss": -0.10,
        "kind": "trend",
        "timeframe": "4h",
    },
    "TrendBreakoutBTC": {
        "label": "TrendBreakoutBTC",
        "port_note": "was 8081",
        "pairs": None,  # filled from top100
        "stake_amount": 90.0,
        "max_open_trades": 10,
        "wallet": 1000.0,
        "tradable_balance_ratio": 0.99,
        "stoploss": -0.10,
        "kind": "trend_btc",
        "timeframe": "4h",
        "btc_mode": "basic",
        "btc_exit": True,
    },
    "VolatilitySqueezeBreakout": {
        "label": "VolatilitySqueezeBreakout",
        "port_note": "was 8082",
        "pairs": ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"],
        "stake_amount": 100.0,
        "max_open_trades": 3,
        "wallet": 1000.0,
        "tradable_balance_ratio": 0.99,
        "stoploss": -0.08,
        "kind": "squeeze",
        "timeframe": "4h",
    },
    "VolatilitySqueeze18": {
        "label": "VolatilitySqueeze18",
        "port_note": "local squeeze18 twin",
        "pairs": ["BTC/USDT", "ETH/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LTC/USDT",
                  "LINK/USDT", "TRX/USDT", "XLM/USDT", "ETC/USDT", "BCH/USDT", "ATOM/USDT",
                  "DOT/USDT", "SOL/USDT", "AVAX/USDT", "NEAR/USDT", "UNI/USDT", "FIL/USDT"],
        "stake_amount": 100.0,
        "max_open_trades": 6,
        "wallet": 1000.0,
        "tradable_balance_ratio": 0.99,
        "stoploss": -0.08,
        "kind": "squeeze",
        "timeframe": "4h",
    },
}


def hard_stop_price(entry: float, stoploss: float, fee: float = FEE) -> float:
    """Price where fee-inclusive profit ratio equals the stoploss (Freqtrade compares profit incl. fees)."""
    # profit = exit*(1-fee) / (entry*(1+fee)) - 1 = stoploss
    return (1.0 + stoploss) * entry * (1.0 + fee) / (1.0 - fee)


def new_bot_state(name: str, cfg: dict) -> dict:
    return {
        "name": name,
        "strategy": name,
        "timeframe": "4h",
        "starting_wallet": cfg["wallet"],
        "cash": cfg["wallet"],
        "stake_amount": cfg["stake_amount"],
        "max_open_trades": cfg["max_open_trades"],
        "fee": FEE,
        "pairs": list(cfg["pairs"]),
        "last_processed_open_ms": None,
        "next_trade_id": 1,
        "open_trades": [],
        "closed_trades": [],
        "equity_curve": [],
        "last_signals": [],
        "notes": [],
    }


# ---------------------------------------------------------------------------
# Paper trading engine
# ---------------------------------------------------------------------------

def candle_row(df: pd.DataFrame, open_ms: int) -> pd.Series | None:
    hit = df.index[df["open_time"] == open_ms]
    if len(hit) == 0:
        return None
    return df.loc[hit[0]]


def next_open_price(raw: pd.DataFrame, signal_open_ms: int) -> tuple[float | None, int | None]:
    """Open of the candle that starts when the signal candle closes."""
    target = signal_open_ms + TF_MS
    row = candle_row(raw, target)
    if row is None:
        return None, None
    return float(row["open"]), int(row["open_time"])


def equity_of(bot: dict, marks: dict[str, float]) -> float:
    eq = float(bot["cash"])
    for t in bot["open_trades"]:
        px = marks.get(t["pair"], t.get("mark_price", t["entry_price"]))
        eq += t["qty"] * px * (1.0 - FEE)
    return eq


def close_trade(bot: dict, trade: dict, exit_price: float, exit_ms: int, reason: str) -> dict:
    proceeds = trade["qty"] * exit_price * (1.0 - FEE)
    cost = trade["stake"] + trade["entry_fee"]
    pnl = proceeds - cost
    pnl_pct = pnl / cost if cost else 0.0
    bot["cash"] = float(bot["cash"]) + proceeds
    closed = {
        "id": trade["id"],
        "pair": trade["pair"],
        "entry_time_utc": trade["entry_time_utc"],
        "entry_time_ms": trade["entry_time_ms"],
        "exit_time_utc": iso_utc(ms_to_utc(exit_ms)),
        "exit_time_ms": exit_ms,
        "entry_price": trade["entry_price"],
        "exit_price": exit_price,
        "qty": trade["qty"],
        "stake": trade["stake"],
        "entry_fee": trade["entry_fee"],
        "exit_fee": trade["qty"] * exit_price * FEE,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "exit_reason": reason,
        "enter_tag": trade.get("enter_tag", ""),
    }
    bot["closed_trades"].append(closed)
    bot["open_trades"] = [t for t in bot["open_trades"] if t["id"] != trade["id"]]
    return closed


def manage_open_trades(bot: dict, cfg: dict, analyzed: dict[str, pd.DataFrame], raw: dict[str, pd.DataFrame], candle_open_ms: int, events: list) -> None:
    """Apply stops using this closed candle's range, then exit signals at its close."""
    candle_close_ms = candle_open_ms + TF_MS - 1
    for trade in list(bot["open_trades"]):
        pair = trade["pair"]
        src = raw.get(pair)
        if src is None:
            continue
        row = candle_row(src, candle_open_ms)
        if row is None:
            continue
        # Trade entered at the open of this candle or earlier.
        if trade["entry_time_ms"] > candle_open_ms:
            continue
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        trade["high_water"] = max(float(trade.get("high_water", trade["entry_price"])), h)

        stop = float(trade["stoploss"])
        if o <= stop:
            closed = close_trade(bot, trade, o, candle_open_ms, "stoploss_gap")
            events.append(("exit", bot["name"], closed))
            continue
        if l <= stop:
            closed = close_trade(bot, trade, stop, candle_close_ms, "stoploss")
            events.append(("exit", bot["name"], closed))
            continue

        adf = analyzed.get(pair)
        if adf is None:
            continue
        arow = candle_row(adf, candle_open_ms)
        if arow is None:
            continue
        if bool(arow["exit"]):
            reason = "exit_signal"
            if cfg["kind"] == "squeeze":
                reason = "close_below_sma20"
            elif cfg["kind"] == "trend_btc":
                reason = "exit_signal_or_btc_down"
            closed = close_trade(bot, trade, c, candle_close_ms, reason)
            events.append(("exit", bot["name"], closed))


def try_entries(
    bot: dict,
    cfg: dict,
    analyzed: dict[str, pd.DataFrame],
    raw: dict[str, pd.DataFrame],
    signal_open_ms: int,
    events: list,
) -> None:
    open_pairs = {t["pair"] for t in bot["open_trades"]}
    signals = []
    for pair in cfg["pairs"]:
        adf = analyzed.get(pair)
        if adf is None:
            continue
        arow = candle_row(adf, signal_open_ms)
        if arow is None:
            continue
        if bool(arow["enter"]):
            signals.append(pair)
    bot["last_signals"] = [
        {"pair": p, "candle_open_utc": iso_utc(ms_to_utc(signal_open_ms))} for p in signals
    ]

    for pair in signals:
        if len(bot["open_trades"]) >= cfg["max_open_trades"]:
            break
        if pair in open_pairs:
            continue
        src = raw.get(pair)
        if src is None:
            continue
        px, entry_open_ms = next_open_price(src, signal_open_ms)
        if px is None or px <= 0:
            continue

        # available balance
        allocated = sum(float(t["stake"]) for t in bot["open_trades"])
        total_balance = float(bot["cash"]) + allocated
        available = total_balance * cfg["tradable_balance_ratio"] - allocated
        stake = float(cfg["stake_amount"])
        if available < stake * (1.0 + FEE):
            stake = available / (1.0 + FEE)
        if stake < 5.0:  # below typical Binance min notional
            continue

        entry_fee = stake * FEE
        qty = stake / px
        stop = hard_stop_price(px, cfg["stoploss"])
        enter_tag = ""
        if cfg["kind"] == "squeeze":
            enter_tag = "squeeze_breakout"
            adf = analyzed.get(pair)
            arow = candle_row(adf, signal_open_ms) if adf is not None else None
            if arow is not None and pd.notna(arow.get("atr")) and float(arow["atr"]) > 0:
                atr_stop = px - 2.0 * float(arow["atr"])
                # custom stop can only tighten the hard stop
                stop = max(stop, atr_stop)
        elif cfg["kind"] == "trend_btc":
            enter_tag = "breakout_btc_basic"

        trade = {
            "id": bot["next_trade_id"],
            "pair": pair,
            "entry_time_ms": entry_open_ms,
            "entry_time_utc": iso_utc(ms_to_utc(entry_open_ms)),
            "signal_candle_open_ms": signal_open_ms,
            "entry_price": px,
            "qty": qty,
            "stake": stake,
            "entry_fee": entry_fee,
            "stoploss": stop,
            "stoploss_pct": (stop / px - 1.0),
            "high_water": px,
            "mark_price": px,
            "unrealized_pnl": -entry_fee - stake * FEE,  # round-trip fee drag at entry mark, refreshed later
            "unrealized_pnl_pct": 0.0,
            "enter_tag": enter_tag,
        }
        bot["next_trade_id"] += 1
        bot["cash"] = float(bot["cash"]) - stake - entry_fee
        bot["open_trades"].append(trade)
        open_pairs.add(pair)
        events.append(("entry", bot["name"], trade))


def refresh_marks(bot: dict, marks: dict[str, float], raw: dict[str, pd.DataFrame], latest_closed_ms: int) -> None:
    for t in bot["open_trades"]:
        px = marks.get(t["pair"])
        if px is None:
            src = raw.get(t["pair"])
            if src is not None and len(src):
                # last available close (may be forming candle close = last price)
                px = float(src["close"].iloc[-1])
            else:
                px = float(t["entry_price"])
        t["mark_price"] = px
        t["high_water"] = max(float(t.get("high_water", t["entry_price"])), px)
        proceeds = t["qty"] * px * (1.0 - FEE)
        cost = t["stake"] + t["entry_fee"]
        t["unrealized_pnl"] = proceeds - cost
        t["unrealized_pnl_pct"] = (proceeds - cost) / cost if cost else 0.0


def snapshot_equity(bot: dict, when_ms: int, marks: dict[str, float]) -> None:
    eq = equity_of(bot, marks)
    point = {
        "time_ms": when_ms,
        "time_utc": iso_utc(ms_to_utc(when_ms)),
        "equity": round(eq, 8),
        "cash": round(float(bot["cash"]), 8),
    }
    curve = bot["equity_curve"]
    if curve and curve[-1]["time_ms"] == when_ms:
        curve[-1] = point
    else:
        curve.append(point)


def closed_split(df: pd.DataFrame, now_ms: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    closed = df[df["close_time"] < now_ms].copy().reset_index(drop=True)
    forming = df[df["close_time"] >= now_ms].copy().reset_index(drop=True)
    return closed, forming


def build_analyzed(cfg: dict, closed: dict[str, pd.DataFrame], btc_closed: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    btc_f = None
    if cfg["kind"] == "trend_btc":
        if btc_closed is None or len(btc_closed) == 0:
            return out
        btc_f = btc_filter_frame(btc_closed)
    for pair in cfg["pairs"]:
        df = closed.get(pair)
        if df is None or len(df) < 30:
            continue
        if cfg["kind"] == "trend":
            out[pair] = trend_breakout_signals(df)
        elif cfg["kind"] == "trend_btc":
            out[pair] = trend_breakout_btc_signals(df, btc_f)
        else:
            out[pair] = squeeze_signals(df)
    return out


def process_bot(
    bot: dict,
    cfg: dict,
    analyzed: dict[str, pd.DataFrame],
    raw_all: dict[str, pd.DataFrame],
    closed: dict[str, pd.DataFrame],
    latest_closed_ms: int,
    marks: dict[str, float],
    events: list,
) -> bool:
    """Advance bot through newly closed candles. Returns True if trading state changed."""
    last = bot.get("last_processed_open_ms")
    if last is not None and int(last) >= int(latest_closed_ms):
        return False

    if last is None:
        # Fresh start: do not replay history. Evaluate the latest closed candle only.
        if not bot["equity_curve"]:
            snapshot_equity(bot, latest_closed_ms + TF_MS, marks)
        try_entries(bot, cfg, analyzed, raw_all, latest_closed_ms, events)
        bot["last_processed_open_ms"] = int(latest_closed_ms)
        refresh_marks(bot, marks, raw_all, latest_closed_ms)
        snapshot_equity(bot, latest_closed_ms + TF_MS, marks)
        return True

    # Catch up every closed candle after the last processed one, in order.
    candle_times = sorted(
        {
            int(t)
            for df in closed.values()
            for t in df["open_time"].tolist()
            if int(last) < int(t) <= int(latest_closed_ms)
        }
    )
    for c_ms in candle_times:
        manage_open_trades(bot, cfg, analyzed, closed, c_ms, events)
        try_entries(bot, cfg, analyzed, raw_all, c_ms, events)
        # marks at this candle close for equity curve
        close_marks = {}
        for pair, df in closed.items():
            row = candle_row(df, c_ms)
            if row is not None:
                close_marks[pair] = float(row["close"])
        refresh_marks(bot, close_marks, closed, c_ms)
        snapshot_equity(bot, c_ms + TF_MS, close_marks)
        bot["last_processed_open_ms"] = int(c_ms)

    refresh_marks(bot, marks, raw_all, latest_closed_ms)
    if candle_times:
        snapshot_equity(bot, int(bot["last_processed_open_ms"]) + TF_MS, marks)
    return True


# ---------------------------------------------------------------------------
# Metrics + dashboard
# ---------------------------------------------------------------------------

def bot_metrics(bot: dict) -> dict:
    closed = bot["closed_trades"]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    if gross_loss > 0:
        pf = gross_win / gross_loss
    elif gross_win > 0:
        pf = None  # infinite
    else:
        pf = None
    marks = {t["pair"]: t.get("mark_price", t["entry_price"]) for t in bot["open_trades"]}
    equity = equity_of(bot, marks)
    start = float(bot["starting_wallet"])
    pnl = equity - start
    pnl_pct = pnl / start if start else 0.0

    curve = [p["equity"] for p in bot["equity_curve"]] or [start]
    peak = curve[0]
    max_dd = 0.0
    for v in curve:
        peak = max(peak, v)
        if peak > 0:
            max_dd = max(max_dd, (peak - v) / peak)
    # include current equity
    peak = max(peak, equity)
    if peak > 0:
        max_dd = max(max_dd, (peak - equity) / peak)

    return {
        "equity": equity,
        "cash": float(bot["cash"]),
        "starting_wallet": start,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "closed_count": len(closed),
        "open_count": len(bot["open_trades"]),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / len(closed)) if closed else None,
        "profit_factor": pf,
        "profit_factor_infinite": bool(gross_loss == 0 and gross_win > 0),
        "max_drawdown": max_dd,
    }


def build_dashboard_payload(state: dict, fetch_info: dict) -> dict:
    bots_out = []
    total_start = 0.0
    total_equity = 0.0
    for name, bot in state["bots"].items():
        m = bot_metrics(bot)
        total_start += m["starting_wallet"]
        total_equity += m["equity"]
        bots_out.append(
            {
                "name": name,
                "timeframe": "4h",
                "pairs": bot["pairs"],
                "pair_count": len(bot["pairs"]),
                "stake_amount": bot["stake_amount"],
                "max_open_trades": bot["max_open_trades"],
                "metrics": m,
                "open_trades": bot["open_trades"],
                "closed_trades": list(reversed(bot["closed_trades"])),
                "equity_curve": bot["equity_curve"],
                "last_signals": bot.get("last_signals", []),
                "last_processed_open_ms": bot.get("last_processed_open_ms"),
                "last_processed_candle_utc": (
                    iso_utc(ms_to_utc(int(bot["last_processed_open_ms"])))
                    if bot.get("last_processed_open_ms")
                    else None
                ),
            }
        )
    updated = datetime.fromisoformat(state["updated_at_iso"])
    return {
        "dry_run": True,
        "title": "Cloud Dry-Run Bots",
        "updated_at_utc": iso_utc(updated),
        "updated_at_pkt": iso_pkt(updated),
        "last_closed_candle_open_utc": state.get("last_closed_candle_open_utc"),
        "last_closed_candle_close_utc": state.get("last_closed_candle_close_utc"),
        "summary": {
            "starting_wallet": total_start,
            "equity": total_equity,
            "pnl": total_equity - total_start,
            "pnl_pct": (total_equity - total_start) / total_start if total_start else 0.0,
            "open_trades": sum(len(b["open_trades"]) for b in state["bots"].values()),
            "closed_trades": sum(len(b["closed_trades"]) for b in state["bots"].values()),
        },
        "fetch": fetch_info,
        "bots": bots_out,
        "disclaimer": "Paper trading only. Dry-run results are not real profit and do not guarantee future results.",
    }


INDEX_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cloud Dry-Run Bots</title>
<style>
  :root {
    --bg: #0b1020;
    --card: #141b2d;
    --card2: #1b2438;
    --text: #e8eefc;
    --muted: #93a0b8;
    --line: #2a3650;
    --green: #3dd68c;
    --red: #ff6b7a;
    --accent: #7aa2ff;
    --amber: #f5c16c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(1200px 600px at 10% -10%, #182445 0%, var(--bg) 55%);
    color: var(--text);
  }
  header { padding: 22px 18px 8px; max-width: 1180px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 14px; line-height: 1.45; }
  main { max-width: 1180px; margin: 0 auto; padding: 8px 18px 40px; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .card {
    background: linear-gradient(180deg, var(--card2), var(--card));
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 14px;
  }
  .k { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .v { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin: 18px 0 12px; }
  .tab {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 8px 14px;
    cursor: pointer;
    font-size: 14px;
  }
  .tab.active { border-color: var(--accent); background: #1c2b4d; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th { color: var(--muted); font-weight: 600; }
  .scroll { overflow-x: auto; }
  h2 { font-size: 18px; margin: 0 0 8px; }
  h3 { font-size: 14px; margin: 16px 0 6px; color: var(--muted); font-weight: 600; }
  .pill {
    display: inline-block;
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--line);
    color: var(--amber);
    margin-left: 6px;
  }
  svg { width: 100%; height: 220px; display: block; }
  .note { color: var(--muted); font-size: 12px; margin-top: 18px; line-height: 1.5; }
  @media (max-width: 800px) {
    .grid { grid-template-columns: repeat(2, 1fr); }
    h1 { font-size: 22px; }
  }
</style>
</head>
<body>
<header>
  <h1>Cloud Dry-Run Bots <span class="pill">paper trading</span></h1>
  <div class="sub" id="meta">Loading live dry-run results…</div>
</header>
<main>
  <section class="grid" id="summary"></section>
  <div class="tabs" id="tabs"></div>
  <section id="bot"></section>
  <p class="note">Dry-run / paper trading only. No exchange API keys, no real orders. Signals use closed 4h candles from Binance public market data. Past results do not guarantee future results.</p>
</main>
<script>
const fmt = (n, d=2) => (n===null || n===undefined || Number.isNaN(n)) ? "—" : Number(n).toLocaleString(undefined, {minimumFractionDigits:d, maximumFractionDigits:d});
const pct = (n) => (n===null || n===undefined) ? "—" : (Number(n)*100).toFixed(2) + "%";
const cls = (n) => Number(n) > 0 ? "pos" : (Number(n) < 0 ? "neg" : "");
const px = (n) => {
  if (n===null || n===undefined) return "—";
  const a = Math.abs(Number(n));
  const d = a >= 100 ? 2 : a >= 1 ? 4 : 8;
  return Number(n).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: d});
};

function chart(points) {
  if (!points || points.length === 0) return "<p class='sub'>No equity snapshots yet.</p>";
  const w = 640, h = 220, pad = 28;
  const ys = points.map(p => Number(p.equity));
  let min = Math.min(...ys), max = Math.max(...ys);
  if (min === max) { min -= 1; max += 1; }
  const x = (i) => pad + (points.length === 1 ? 0 : i * (w - pad*2) / (points.length - 1));
  const y = (v) => pad + (max - v) * (h - pad*2) / (max - min);
  const d = points.map((p,i) => (i?"L":"M") + x(i).toFixed(1) + "," + y(Number(p.equity)).toFixed(1)).join(" ");
  const last = ys[ys.length-1];
  const color = last >= ys[0] ? "#3dd68c" : "#ff6b7a";
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Equity curve">
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#2a3650"/>
    <path d="${d}" fill="none" stroke="${color}" stroke-width="2.5"/>
    <text x="${pad}" y="16" fill="#93a0b8" font-size="12">${fmt(max)}</text>
    <text x="${pad}" y="${h-8}" fill="#93a0b8" font-size="12">${fmt(min)}</text>
  </svg>`;
}

function tradesTable(rows, open) {
  if (!rows || rows.length === 0) return "<p class='sub'>None yet.</p>";
  if (open) {
    return `<div class="scroll"><table><thead><tr>
      <th>ID</th><th>Pair</th><th>Entry (UTC)</th><th>Entry</th><th>Mark</th><th>Qty</th><th>Stake</th><th>Stop</th><th>High</th><th>Unrealized</th>
    </tr></thead><tbody>${rows.map(t => `<tr>
      <td>#${t.id}</td><td>${t.pair}</td><td>${t.entry_time_utc||""}</td>
      <td>${px(t.entry_price)}</td><td>${px(t.mark_price)}</td><td>${px(t.qty)}</td>
      <td>${fmt(t.stake)}</td><td>${px(t.stoploss)}</td><td>${px(t.high_water)}</td>
      <td class="${cls(t.unrealized_pnl)}">${fmt(t.unrealized_pnl)} (${pct(t.unrealized_pnl_pct)})</td>
    </tr>`).join("")}</tbody></table></div>`;
  }
  return `<div class="scroll"><table><thead><tr>
    <th>ID</th><th>Pair</th><th>Entry (UTC)</th><th>Exit (UTC)</th><th>Entry</th><th>Exit</th><th>P&L</th><th>Reason</th>
  </tr></thead><tbody>${rows.map(t => `<tr>
    <td>#${t.id}</td><td>${t.pair}</td><td>${t.entry_time_utc||""}</td><td>${t.exit_time_utc||""}</td>
    <td>${px(t.entry_price)}</td><td>${px(t.exit_price)}</td>
    <td class="${cls(t.pnl)}">${fmt(t.pnl)} (${pct(t.pnl_pct)})</td>
    <td>${t.exit_reason||""}</td>
  </tr>`).join("")}</tbody></table></div>`;
}

function renderBot(bot) {
  const m = bot.metrics;
  const pf = m.profit_factor_infinite ? "∞" : (m.profit_factor===null ? "—" : fmt(m.profit_factor));
  const sig = (bot.last_signals||[]).map(s => s.pair).join(", ") || "none on last closed candle";
  document.getElementById("bot").innerHTML = `
    <div class="card">
      <h2>${bot.name} <span class="pill">${bot.timeframe} · ${bot.pair_count} pairs · stake ${fmt(bot.stake_amount,0)} · max ${bot.max_open_trades} open</span></h2>
      <div class="grid">
        <div><div class="k">Equity</div><div class="v">${fmt(m.equity)} USDT</div></div>
        <div><div class="k">Total P&L</div><div class="v ${cls(m.pnl)}">${fmt(m.pnl)} (${pct(m.pnl_pct)})</div></div>
        <div><div class="k">Win rate</div><div class="v">${m.win_rate===null ? "—" : pct(m.win_rate)}</div></div>
        <div><div class="k">Profit factor</div><div class="v">${pf}</div></div>
        <div><div class="k">Max drawdown</div><div class="v">${pct(m.max_drawdown)}</div></div>
        <div><div class="k">Cash</div><div class="v">${fmt(m.cash)}</div></div>
        <div><div class="k">Open / closed</div><div class="v">${m.open_count} / ${m.closed_count}</div></div>
        <div><div class="k">Last closed candle</div><div class="v" style="font-size:14px">${bot.last_processed_candle_utc || "—"}</div></div>
      </div>
      <h3>Equity curve</h3>
      ${chart(bot.equity_curve)}
      <h3>Open trades</h3>
      ${tradesTable(bot.open_trades, true)}
      <h3>Closed trades</h3>
      ${tradesTable(bot.closed_trades, false)}
      <h3>Entry signals on last processed candle</h3>
      <p class="sub">${sig}</p>
    </div>`;
}

async function main() {
  const res = await fetch("data.json", {cache: "no-store"});
  const data = await res.json();
  const f = data.fetch || {};
  document.getElementById("meta").textContent =
    `Updated ${data.updated_at_pkt} · ${data.updated_at_utc} · Last closed 4h candle opened ${data.last_closed_candle_open_utc || "—"} · Pairs fetched ${f.succeeded ?? "—"}/${f.requested ?? "—"}` +
    ((f.failed && f.failed.length) ? ` · Skipped: ${f.failed.join(", ")}` : "");
  const s = data.summary;
  document.getElementById("summary").innerHTML = `
    <div class="card"><div class="k">Combined equity</div><div class="v">${fmt(s.equity)} USDT</div></div>
    <div class="card"><div class="k">Combined P&L</div><div class="v ${cls(s.pnl)}">${fmt(s.pnl)} (${pct(s.pnl_pct)})</div></div>
    <div class="card"><div class="k">Open trades</div><div class="v">${s.open_trades}</div></div>
    <div class="card"><div class="k">Closed trades</div><div class="v">${s.closed_trades}</div></div>`;
  const tabs = document.getElementById("tabs");
  data.bots.forEach((b, i) => {
    const btn = document.createElement("button");
    btn.className = "tab" + (i===0 ? " active" : "");
    btn.textContent = b.name;
    btn.onclick = () => {
      [...tabs.children].forEach(x => x.classList.remove("active"));
      btn.classList.add("active");
      renderBot(b);
    };
    tabs.appendChild(btn);
  });
  if (data.bots.length) renderBot(data.bots[0]);
}
main().catch(err => {
  document.getElementById("meta").textContent = "Could not load data.json: " + err;
});
</script>
</body>
</html>
"""


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp.replace(path)


def notify_discord(events: list) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url or not events:
        return
    lines = ["**Dry-run bot update** (paper trading)"]
    for kind, bot_name, trade in events[:20]:
        if kind == "entry":
            lines.append(
                f"ENTRY {bot_name} {trade['pair']} @ {trade['entry_price']:.8g} stake {trade['stake']:.2f}"
            )
        else:
            lines.append(
                f"EXIT {bot_name} {trade['pair']} @ {trade['exit_price']:.8g} "
                f"P&L {trade['pnl']:.2f} ({trade['exit_reason']})"
            )
    try:
        requests.post(url, json={"content": "\n".join(lines)[:1900]}, timeout=15)
    except requests.RequestException as exc:
        print(f"Discord notify failed: {exc}", file=sys.stderr)


def load_state() -> dict | None:
    if not STATE_PATH.exists():
        return None
    with open(STATE_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    t0 = time.time()
    BOTS["TrendBreakoutBTC"]["pairs"] = load_top100()

    all_pairs = []
    for cfg in BOTS.values():
        for p in cfg["pairs"]:
            if p not in all_pairs:
                all_pairs.append(p)
    if "BTC/USDT" not in all_pairs:
        all_pairs.append("BTC/USDT")

    print(f"Fetching {len(all_pairs)} unique pairs from {BINANCE_KLINES} ...")
    fetched, failed = fetch_all(all_pairs)
    now = now_utc()
    now_ms = int(now.timestamp() * 1000)

    closed: dict[str, pd.DataFrame] = {}
    raw_all: dict[str, pd.DataFrame] = {}
    for pair, df in fetched.items():
        c, _forming = closed_split(df, now_ms)
        if len(c) == 0:
            failed[pair] = "no closed candles"
            continue
        closed[pair] = c
        raw_all[pair] = df  # includes forming candle so next open is known

    if "BTC/USDT" not in closed:
        print("BTC/USDT data unavailable; cannot evaluate safely.", file=sys.stderr)
        return 2

    latest_closed_ms = int(closed["BTC/USDT"]["open_time"].iloc[-1])
    # Use the most common latest closed open among pairs, but BTC is the clock.
    print(
        f"Latest closed 4h candle open: {iso_utc(ms_to_utc(latest_closed_ms))} "
        f"(closes {iso_utc(ms_to_utc(latest_closed_ms + TF_MS))})"
    )

    prices = fetch_prices(list(raw_all.keys()))
    marks = dict(prices)
    for pair, df in raw_all.items():
        if pair not in marks and len(df):
            marks[pair] = float(df["close"].iloc[-1])

    state = load_state()
    fresh = state is None
    if fresh:
        state = {
            "version": STATE_VERSION,
            "dry_run": True,
            "updated_at_iso": now.isoformat(),
            "bots": {},
        }
    for name, cfg in BOTS.items():
        if name not in state["bots"]:
            state["bots"][name] = new_bot_state(name, cfg)
        state["bots"][name]["pairs"] = list(cfg["pairs"])

    # Idempotent fast path: every bot already processed this closed candle.
    already = all(
        state["bots"][name].get("last_processed_open_ms") is not None
        and int(state["bots"][name]["last_processed_open_ms"]) >= latest_closed_ms
        for name in BOTS
    )
    if already and not fresh:
        elapsed = time.time() - t0
        print(
            f"No new closed 4h candle since last run. State unchanged (idempotent). "
            f"Runtime {elapsed:.2f}s. Pairs ok {len(closed)}/{len(all_pairs)}."
        )
        if failed:
            print("Skipped pairs: " + ", ".join(f"{p} ({e})" for p, e in sorted(failed.items())))
        return 0

    events: list = []
    btc_closed = closed.get("BTC/USDT")
    for name, cfg in BOTS.items():
        analyzed = build_analyzed(cfg, closed, btc_closed)
        changed = process_bot(
            state["bots"][name],
            cfg,
            analyzed,
            raw_all,
            closed,
            latest_closed_ms,
            marks,
            events,
        )
        bot = state["bots"][name]
        m = bot_metrics(bot)
        print(
            f"{name}: changed={changed} open={len(bot['open_trades'])} "
            f"closed={len(bot['closed_trades'])} equity={m['equity']:.2f} "
            f"signals={len(bot.get('last_signals', []))}"
        )
        if bot.get("last_signals"):
            print("  signals: " + ", ".join(s["pair"] for s in bot["last_signals"]))

    state["updated_at_iso"] = now.isoformat()
    state["last_closed_candle_open_ms"] = latest_closed_ms
    state["last_closed_candle_open_utc"] = iso_utc(ms_to_utc(latest_closed_ms))
    state["last_closed_candle_close_utc"] = iso_utc(ms_to_utc(latest_closed_ms + TF_MS))
    state["dry_run"] = True
    fetch_info = {
        "requested": len(all_pairs),
        "succeeded": len(closed),
        "failed": [f"{p}: {e}" for p, e in sorted(failed.items())],
        "source": BINANCE_KLINES,
    }
    state["fetch"] = fetch_info

    write_json(STATE_PATH, state)
    payload = build_dashboard_payload(state, fetch_info)
    write_json(DATA_JSON, payload)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_HTML.write_text(INDEX_TEMPLATE, encoding="utf-8")

    notify_discord(events)
    elapsed = time.time() - t0
    print(f"Pairs succeeded: {len(closed)}/{len(all_pairs)}")
    if failed:
        print("Skipped pairs: " + ", ".join(f"{p} ({e})" for p, e in sorted(failed.items())))
    else:
        print("Skipped pairs: none")
    print(f"Events this run: {len(events)}")
    for kind, bot_name, trade in events:
        if kind == "entry":
            print(f"  ENTRY {bot_name} {trade['pair']} @ {trade['entry_price']}")
        else:
            print(f"  EXIT {bot_name} {trade['pair']} @ {trade['exit_price']} pnl={trade['pnl']:.4f} {trade['exit_reason']}")
    print(f"Runtime {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
