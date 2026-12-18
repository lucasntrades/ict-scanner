"""Round 6: test the FROZEN S1-S4 rules (scanner/portfolio2.py) on data they have never seen.

1. Older years, 2016 to Dec 2023, on EURUSD / GBPUSD / XAUUSD (all research so far used Dec 2023 onward).
2. Five more liquid pairs, 2016 to Dec 2026: USDJPY, AUDUSD, USDCAD, EURJPY, GBPJPY.

Rules, parameters and costs are fixed before any of this data is looked at (17 Dec 2026). Nothing is tuned here.

PASS RULE, written down before the run (one strategy on one market):
  - at least 150 trades over 2016-2026, and
  - average R per trade after spread > 0 in BOTH the OLD period (before 2023-12-10) and the RECENT period
    (2023-12-10 onward), and
  - at least 6 of the 11 calendar years positive.
A market that fails may not be added to the live bot. Live signals stay PAPER either way.

Modes (env MODE):
  fetch  - SYMBOL, YEAR: download one calendar year of Dukascopy M1, save 5-min bars to m5/{SYMBOL}_{YEAR}.csv.gz
  test   - load every m5/*.csv.gz and print the report
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import config as C
from . import dukascopy, lab
from .lab import Bars, DayCtx, stats
from .lab2 import X
from .portfolio2 import SHORTLIST, maven

NEW = ("USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY")
OLD3 = ("EURUSD", "GBPUSD", "XAUUSD")
RECENT = pd.Timestamp("2023-12-10", tz=C.TZ)

# Costs for the new pairs: typical prop-firm spread plus commission, on the cautious side.
dukascopy.POINT.update({"USDJPY": 1e3, "AUDUSD": 1e5, "USDCAD": 1e5, "EURJPY": 1e3, "GBPJPY": 1e3})
lab.SPREAD.update({"USDJPY": 0.010, "AUDUSD": 0.00010, "USDCAD": 0.00015, "EURJPY": 0.015, "GBPJPY": 0.025})
lab.MIN_RISK.update({"USDJPY": 0.04, "AUDUSD": 0.0003, "USDCAD": 0.0004, "EURJPY": 0.05, "GBPJPY": 0.06})


def fetch(symbol: str, year: int):
    import concurrent.futures as cf
    import time
    cache = "dukas_cache"
    os.makedirs(cache, exist_ok=True)
    end = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=1))
    dates = [d for d in pd.date_range(f"{year}-01-01", end, freq="D") if d.dayofweek != 5]
    t0 = time.time()
    with cf.ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda d: dukascopy._day(symbol, d, cache), dates))
    got = [p for p in parts if p is not None and len(p)]
    missing = [d for d, p in zip(dates, parts) if p is None and d.dayofweek < 5 and not (d.month == 1 and d.day == 1) and not (d.month == 12 and d.day == 25)]
    m1 = pd.concat(got).sort_index()
    m1.index = m1.index.tz_convert(C.TZ)
    m5 = m1.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    os.makedirs("m5", exist_ok=True)
    m5.to_csv(f"m5/{symbol}_{year}.csv.gz")
    print(f"{symbol} {year}: {len(got)} days, {len(m5)} M5 bars, {len(missing)} weekdays missing, {time.time() - t0:.0f}s", flush=True)


def load(symbol):
    files = sorted(glob.glob(f"m5/**/{symbol}_*.csv.gz", recursive=True))
    if not files:
        return None
    df = pd.concat(pd.read_csv(f, index_col=0) for f in files)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(C.TZ)
    df = df[~df.index.duplicated()].sort_index()
    return df


def yearly(tr):
    s = pd.Series([r for _, r in tr], index=pd.DatetimeIndex([t for t, _ in tr]))
    return s.groupby(s.index.year).agg(["count", "sum", "mean"])


def verdict(tr):
    old = stats([r for t, r in tr if t < RECENT])
    new = stats([r for t, r in tr if t >= RECENT])
    y = yearly(tr) if tr else pd.DataFrame(columns=["count", "sum", "mean"])
    ypos = int((y["sum"] > 0).sum())
    ok = len(tr) >= 150 and old["n"] and new["n"] and old["r"] > 0 and new["r"] > 0 and ypos >= 6
    return ok, old, new, y, ypos


def main():
    syms = [s for s in OLD3 + NEW if load(s) is not None]
    bars = {}
    for s in syms:
        df = load(s)
        print(f"{s}: {len(df)} M5 bars, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}")
        bars[s] = Bars(df)
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    print(f"\nOLD = before {RECENT:%Y-%m-%d} (never seen). RECENT = after (used in earlier rounds for the original 3 markets).")
    print("R per trade after spread. PASS = n>=150, R/trade>0 in OLD and RECENT, >=6 of 11 years positive.\n")
    rows, passed, alltr = [], [], {}
    for name, (orig, fn) in SHORTLIST.items():
        code = name.split()[0]
        print(f"## {name}   (live on: {', '.join(orig)})")
        for s in syms:
            tr = sorted(fn(bars[s], xs[s], dcs[s], s))
            alltr[(code, s)] = tr
            ok, old, new, y, ypos = verdict(tr)
            tag = "PASS" if ok else "fail"
            if ok:
                passed.append((code, s))
            yrs = " ".join(f"{int(k) % 100:02d}:{v:+.0f}" for k, v in y["sum"].items())
            print(f"  {s} {tag}{' (live)' if s in orig else ''}: OLD n={old['n']} R/tr={old['r']:+.3f} tot={old['tot']:+.1f} "
                  f"PF={old['pf']:.2f} DD={old['dd']:.0f} | RECENT n={new['n']} R/tr={new['r']:+.3f} tot={new['tot']:+.1f} "
                  f"| years+ {ypos}/{len(y)} [{yrs}]")
            rows += [(code, s, t, r) for t, r in tr]
        print()
    print("## PASSED:", ", ".join(f"{c} {s}" for c, s in passed) or "none")

    def book(keys, label):
        tr = sorted(x for k in keys for x in alltr[k])
        if not tr:
            return
        st = stats([r for _, r in tr])
        old = stats([r for t, r in tr if t < RECENT])
        y = yearly(tr)
        m = pd.Series([r for _, r in tr], index=pd.DatetimeIndex([t for t, _ in tr])).resample("ME").sum()
        print(f"\n## {label}: n={st['n']} R/tr={st['r']:+.3f} tot={st['tot']:+.1f}R maxDD={st['dd']:.1f}R | OLD R/tr={old['r']:+.3f} "
              f"| months+ {(m > 0).sum()}/{len(m)}, worst month {m.min():+.1f}R")
        print("  years: " + " ".join(f"{int(k)}:{v:+.0f}R({int(c)})" for k, v, c in zip(y.index, y["sum"], y["count"])))
        for rp in (0.005, 0.0025, 0.001):
            res = []
            for q0 in pd.date_range("2017-01-01", "2026-01-01", freq="YS", tz=C.TZ):
                sub = [(t, r) for t, r in tr if t >= q0]
                if not sub:
                    continue
                br, bal, when = maven(sub, rp)
                res.append(f"{q0.year}:{'BLOWN ' + format(when, '%Y-%m') if br else 'ok'}")
            print(f"  Maven $5k at {rp:.2%} risk, starting each Jan: " + ", ".join(res))

    live = [(c, s) for name, (orig, _) in SHORTLIST.items() for c in [name.split()[0]] for s in orig if s in syms]
    book(live, "CURRENT LIVE SET (S1-S4 on their chosen markets), 2016-2026")
    book(passed, "EVERYTHING THAT PASSED")
    for c in ("S1", "S2", "S3", "S4"):
        book([k for k in passed if k[0] == c], f"{c} on its passing markets")
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows, columns=["code", "symbol", "time", "r"]).to_csv("results/widen_trades.csv.gz", index=False)


if __name__ == "__main__":
    if os.environ.get("MODE") == "fetch":
        fetch(os.environ["SYMBOL"], int(os.environ["YEAR"]))
    else:
        main()
