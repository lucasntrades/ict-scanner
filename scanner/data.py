"""Price data: Twelve Data (live) and CSV files (replay, e.g. MT5 exports)."""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

import pandas as pd

from . import config as C

TD_URL = "https://api.twelvedata.com/time_series"


def _get(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "ict-scanner/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def twelvedata(symbol: str, interval: str = "5min", outputsize: int = 5000, api_key: str | None = None) -> pd.DataFrame:
    """Fetch bars in New York time. Costs one API credit per call."""
    return twelvedata_td(C.SYMBOLS[symbol]["td"], interval, outputsize, api_key)


def twelvedata_td(td_symbol: str, interval: str = "1h", outputsize: int = 400, api_key: str | None = None) -> pd.DataFrame:
    """Same as twelvedata() for a raw Twelve Data symbol (e.g. SPY)."""
    symbol = td_symbol
    api_key = api_key or os.environ["TWELVEDATA_API_KEY"]
    q = urllib.parse.urlencode({
        "symbol": td_symbol, "interval": interval, "outputsize": outputsize,
        "timezone": C.TZ, "order": "ASC", "apikey": api_key,
    })
    data = _get(f"{TD_URL}?{q}")
    if data.get("status") != "ok":
        raise RuntimeError(f"Twelve Data error for {symbol}: {data.get('message', data)}")
    df = pd.DataFrame(data["values"])
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("datetime"))).tz_localize(C.TZ, ambiguous="NaT", nonexistent="shift_forward")
    df = df[df.index.notna()]
    df = df[["open", "high", "low", "close"]].astype(float)
    return df[~df.index.duplicated()].sort_index()


def drop_open_bar(df: pd.DataFrame, now: pd.Timestamp, bar=pd.Timedelta(minutes=5)) -> pd.DataFrame:
    """Keep only bars that have closed."""
    return df[df.index + bar <= now]


def load_csv(path: str, source_tz: str = "Etc/GMT-2") -> pd.DataFrame:
    """Load bars from CSV and convert to New York time.

    Accepts MT5 exports (tab separated: <DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> ...) or a plain
    CSV with datetime,open,high,low,close. MT5 broker server time is usually GMT+2 in winter and
    GMT+3 in summer (aligned to New York 17:00). Pass source_tz="NY-close" to apply that rule
    automatically, or any tz name such as "UTC".
    """
    raw = pd.read_csv(path, sep=None, engine="python")
    cols = {c.strip("<>").lower(): c for c in raw.columns}
    if "date" in cols and "time" in cols:
        dt = pd.to_datetime(raw[cols["date"]].astype(str) + " " + raw[cols["time"]].astype(str))
    else:
        first = list(raw.columns)[0]
        dt = pd.to_datetime(raw[first])
    df = pd.DataFrame({k: raw[cols[k]].astype(float) for k in ("open", "high", "low", "close")})
    df.index = pd.DatetimeIndex(dt)
    if df.index.tz is None:
        if source_tz == "NY-close":
            # server time = NY time + 7h all year round
            df.index = (df.index - pd.Timedelta(hours=7)).tz_localize(C.TZ, ambiguous="NaT", nonexistent="shift_forward")
            df = df[df.index.notna()]
        else:
            df.index = df.index.tz_localize(source_tz)
    df.index = df.index.tz_convert(C.TZ)
    df = df[~df.index.duplicated()].sort_index()
    if len(df) > 2 and (df.index[1] - df.index[0]) < pd.Timedelta(minutes=5):
        df = df.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return df


def news_events() -> list[dict]:
    """High-impact events this week for USD/EUR/GBP (Forex Factory weekly feed). Empty list on failure."""
    try:
        evs = _get(C.NEWS_URL, timeout=15)
    except Exception:
        return []
    out = []
    for e in evs:
        if e.get("impact") != "High" or e.get("country") not in C.NEWS_CURRENCIES:
            continue
        try:
            t = pd.Timestamp(e["date"]).tz_convert(C.TZ)
        except Exception:
            continue
        out.append(dict(time=t, currency=e["country"], title=e.get("title", "")))
    return out


def news_near(events: list[dict], symbol: str, t: pd.Timestamp, minutes: int = C.NEWS_WINDOW_MIN) -> list[dict]:
    ccy = {"EURUSD": {"EUR", "USD"}, "GBPUSD": {"GBP", "USD"}, "XAUUSD": {"USD"}}[symbol]
    w = pd.Timedelta(minutes=minutes)
    return [e for e in events if e["currency"] in ccy and t - pd.Timedelta(minutes=5) <= e["time"] <= t + w]
