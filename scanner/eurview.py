"""Snapshot of one market for a discretionary trade review (no alerts). Env: SYM (default EURUSD)."""
from __future__ import annotations

import os

import pandas as pd

from . import config as C
from .data import _get, twelvedata

SYM = os.environ.get("SYM") or "EURUSD"


def fvgs(df, n=40):
    out = []
    for i in range(2, len(df)):
        a, c = df.iloc[i - 2], df.iloc[i]
        if c.low > a.high:
            out.append(("bull", df.index[i - 1], a.high, c.low))
        if c.high < a.low:
            out.append(("bear", df.index[i - 1], c.high, a.low))
    return out[-n:]


def main():
    pip = C.SYMBOLS[SYM]["pip"]
    now = pd.Timestamp.now(tz=C.TZ)
    print(f"Now {now:%Y-%m-%d %H:%M} NY ({now.tz_convert('UTC'):%H:%M} UTC)  {SYM}")
    print("\n=== Calendar this week, high/medium, USD/EUR ===")
    try:
        for e in _get(C.NEWS_URL, timeout=20):
            if e.get("country") in ("USD", "EUR") and e.get("impact") in ("High", "Medium"):
                t = pd.Timestamp(e["date"]).tz_convert(C.TZ)
                print(f"  {t:%a %d %H:%M} {e['country']} {e['impact']:6} {e['title']} fcst={e.get('forecast')} prev={e.get('previous')}")
    except Exception as ex:
        print("calendar failed:", ex)
    d = twelvedata(SYM, "1day", 260)
    print("\n=== Daily last 15 ===")
    print(d.tail(15).round(5).to_string())
    for n in (20, 50, 100, 200):
        print(f"  MA{n} {d.close.tail(n).mean():.5f}")
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    print(f"  ATR14 {tr.tail(14).mean()/pip:.1f} pips  ATR100 {tr.tail(100).mean()/pip:.1f}")
    print(f"  20d high {d.high.tail(20).max():.5f} low {d.low.tail(20).min():.5f}; 60d high {d.high.tail(60).max():.5f} low {d.low.tail(60).min():.5f}")
    w = twelvedata(SYM, "1week", 12)
    print("\n=== Weekly last 6 ===")
    print(w.tail(6).round(5).to_string())
    h = twelvedata(SYM, "1h", 200)
    print("\n=== 1h last 60 ===")
    print(h.tail(60).round(5).to_string())
    print("\n=== 1h FVGs (last 15) ===")
    for k, t, lo, hi in fvgs(h.tail(120), 15):
        print(f"  {k} {t:%a %H:%M} {lo:.5f}-{hi:.5f}")
    m = twelvedata(SYM, "5min", 600)
    start = (now - pd.Timedelta(days=1)).normalize() + pd.Timedelta(hours=17)
    if now.hour >= 17:
        start += pd.Timedelta(days=1)
    t = m[m.index >= start]
    print(f"\n=== 5-min bars since {start:%a %H:%M} NY ===")
    print(t.round(5).to_string())
    print("\n=== Session ranges (NY time) ===")
    for name, a, b in [("Asia 19-00", start + pd.Timedelta(hours=2), start + pd.Timedelta(hours=7)),
                       ("00-02", start + pd.Timedelta(hours=7), start + pd.Timedelta(hours=9)),
                       ("London 02-05", start + pd.Timedelta(hours=9), start + pd.Timedelta(hours=12)),
                       ("05-now", start + pd.Timedelta(hours=12), now)]:
        x = t[(t.index >= a) & (t.index < b)]
        if len(x):
            print(f"  {name:12} high {x.high.max():.5f} @ {x.high.idxmax():%H:%M}  low {x.low.min():.5f} @ {x.low.idxmin():%H:%M}")
    print(f"  Day open (17:00) {t.open.iloc[0]:.5f}; midnight open {t[t.index >= start + pd.Timedelta(hours=7)].open.iloc[0]:.5f}")
    print("\n=== 5-min FVGs today ===")
    for k, tt, lo, hi in fvgs(t, 30):
        print(f"  {k} {tt:%H:%M} {lo:.5f}-{hi:.5f}")
    m15 = m.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    print("\n=== 15-min FVGs last 2 days ===")
    for k, tt, lo, hi in fvgs(m15.tail(200), 25):
        print(f"  {k} {tt:%a %H:%M} {lo:.5f}-{hi:.5f}")
    other = "GBPUSD" if SYM == "EURUSD" else "EURUSD"
    if SYM in ("EURUSD", "GBPUSD"):
        g = twelvedata(other, "5min", 300)
        g = g[g.index >= start]
        print(f"\n=== {other} today (SMT check) ===")
        for name, a, b in [("Asia", 2, 7), ("London 02-05", 9, 12), ("05-now", 12, 30)]:
            x = g[(g.index >= start + pd.Timedelta(hours=a)) & (g.index < start + pd.Timedelta(hours=b))]
            if len(x):
                print(f"  {name:12} high {x.high.max():.5f} @ {x.high.idxmax():%H:%M}  low {x.low.min():.5f} @ {x.low.idxmin():%H:%M}  last {x.close.iloc[-1]:.5f}")


if __name__ == "__main__":
    main()
