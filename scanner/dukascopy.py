"""Free historical M1 candles from Dukascopy (runs on GitHub; Claude's sandbox can't reach it).

Day files: https://datafeed.dukascopy.com/datafeed/{SYM}/{YYYY}/{MM-1:02}/{DD:02}/BID_candles_min_1.bi5
LZMA-compressed records of 24 bytes: seconds from 00:00 UTC, open, close, low, high (int, price x point), volume (float).
"""
from __future__ import annotations

import concurrent.futures as cf
import lzma
import os
import struct
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from . import config as C

POINT = {"EURUSD": 1e5, "GBPUSD": 1e5, "XAUUSD": 1e3,
         # round 11: indices, metals, energy, crypto (checked against live prices 18 Dec 2026)
         "USA500IDXUSD": 1e3, "USATECHIDXUSD": 1e3, "USA30IDXUSD": 1e3, "DEUIDXEUR": 1e3, "GBRIDXGBP": 1e3,
         "JPNIDXJPY": 1e3, "XAGUSD": 1e3, "LIGHTCMDUSD": 1e3, "BTCUSD": 10.0}
URL = "https://datafeed.dukascopy.com/datafeed/{s}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"


def _day(symbol: str, day: pd.Timestamp, cache: str):
    path = os.path.join(cache, f"{symbol}_{day:%Y%m%d}.bi5")
    if not os.path.exists(path):
        url = URL.format(s=symbol, y=day.year, m=day.month - 1, d=day.day)
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    raw = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raw = b""
                    break
                if attempt == 0:
                    print(f"HTTP {e.code} for {symbol} {day:%Y-%m-%d}, retrying", flush=True)
                time.sleep(2 ** attempt)
            except Exception:
                time.sleep(2 ** attempt)
        else:
            print(f"failed {symbol} {day:%Y-%m-%d}")
            return None
        with open(path, "wb") as fh:
            fh.write(raw)
    raw = open(path, "rb").read()
    if not raw:
        return None
    try:
        data = lzma.decompress(raw)
    except lzma.LZMAError:
        return None
    n = len(data) // 24
    rec = np.frombuffer(data[: n * 24], dtype=np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")]))
    p = POINT[symbol]
    col = lambda k: rec[k].astype(rec[k].dtype.newbyteorder("=")).astype("float64")
    df = pd.DataFrame({"open": col("o") / p, "high": col("h") / p, "low": col("l") / p, "close": col("c") / p, "v": col("v")},
                      index=pd.DatetimeIndex(day.tz_localize("UTC") + pd.to_timedelta(col("t").astype("int64"), unit="s")))
    return df[df.v > 0].drop(columns="v")  # zero-volume rows are filler (market closed)


def history(symbol: str, days: int, end: pd.Timestamp | None = None, cache: str = "dukas_cache") -> pd.DataFrame:
    os.makedirs(cache, exist_ok=True)
    end = (end or pd.Timestamp.utcnow().tz_localize(None)).normalize() - pd.Timedelta(days=1)
    dates = [d for d in pd.date_range(end - pd.Timedelta(days=days), end, freq="D") if d.dayofweek != 5]
    t0 = time.time()
    done = [0]

    def get(d):
        r = _day(symbol, d, cache)
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"{symbol}: {done[0]}/{len(dates)} days fetched ({time.time() - t0:.0f}s)", flush=True)
        return r
    with cf.ThreadPoolExecutor(4) as ex:
        parts = [p for p in ex.map(get, dates) if p is not None and len(p)]
    m1 = pd.concat(parts).sort_index()
    m1.index = m1.index.tz_convert(C.TZ)
    m5 = m1.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    print(f"{symbol}: {len(parts)} days, {len(m5)} M5 bars, {m5.index.min()} to {m5.index.max()}", flush=True)
    return m5
