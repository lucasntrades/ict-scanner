"""Explain a big move: 1-min bars around it on all markets, plus every calendar event that day."""
from __future__ import annotations

import os

import pandas as pd

from . import config as C
from .data import _get, twelvedata

DAY = os.environ.get("DAY")  # NY date, default today


def main():
    now = pd.Timestamp.now(tz=C.TZ)
    day = pd.Timestamp(DAY).date() if DAY else now.date()
    print(f"Now {now:%Y-%m-%d %H:%M} NY  ({now.tz_convert('UTC'):%H:%M} UTC)")
    print("\n=== Calendar (all impacts, USD/EUR/GBP + any), NY time ===")
    try:
        for e in _get(C.NEWS_URL, timeout=20):
            t = pd.Timestamp(e["date"]).tz_convert(C.TZ)
            if t.date() == day:
                print(f"  {t:%H:%M} {e.get('country'):4} {e.get('impact'):7} {e.get('title')}  "
                      f"fcst={e.get('forecast')} prev={e.get('previous')} act={e.get('actual', '')}")
    except Exception as ex:
        print("calendar failed:", ex)
    frames = {}
    for s in C.SYMBOLS:
        df = twelvedata(s, "1min", 1200)
        frames[s] = df[df.index.date == day]
    g = frames["XAUUSD"]
    print("\n=== Biggest 15-min moves today (gold) ===")
    ch = (g.close - g.close.shift(15)).dropna()
    for t, v in ch.abs().sort_values(ascending=False).head(40).items():
        print(f"  {t:%H:%M} NY  {ch[t]:+.2f}")
    print("\n=== 5-min bars 06:30 -> now, all markets (NY time) ===")
    r = {s: f.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna() for s, f in frames.items()}
    idx = r["XAUUSD"].index
    idx = idx[(idx.hour * 60 + idx.minute) >= 6 * 60 + 30]
    print("  time   gold O/H/L/C (chg)               EURUSD C (chg pips)   GBPUSD C (chg pips)")
    for t in idx:
        x = r["XAUUSD"].loc[t]
        line = f"  {t:%H:%M}  {x.open:.2f} {x.high:.2f} {x.low:.2f} {x.close:.2f} ({x.close-x.open:+.2f})"
        for s in ("EURUSD", "GBPUSD"):
            if t in r[s].index:
                y = r[s].loc[t]
                line += f"   {y.close:.5f} ({(y.close-y.open)/C.SYMBOLS[s]['pip']:+.1f})"
        print(line)
    print("\n=== Session ranges today (gold) ===")
    for name, a, b in [("Asia 20-00 prev", None, None), ("00-02", "00:00", "02:00"), ("London 02-05", "02:00", "05:00"),
                       ("07-08 NY open", "07:00", "08:00"), ("since 08:00", "08:00", "23:59")]:
        if a is None:
            continue
        w = g.between_time(a, b)
        if len(w):
            print(f"  {name:14} high {w.high.max():.2f} @ {w.high.idxmax():%H:%M}  low {w.low.min():.2f} @ {w.low.idxmin():%H:%M}")
    d = twelvedata("XAUUSD", "1day", 70)
    print("\n=== Gold daily (last 8) ===")
    print(d.tail(8).round(2).to_string())
    print(f"  MA20 {d.close.tail(20).mean():.2f}  MA50 {d.close.tail(50).mean():.2f}")


if __name__ == "__main__":
    main()
