"""Idea 1 from the profitability research: re-test S1-S4 with full trading costs.

The lab charges one flat cost per trade (lab.SPREAD, in price units, divided by the trade's risk).
Here that cost is swapped for each scenario below and the frozen shortlist is re-run unchanged.

Maven commission (maventrading.com/faqs): $4 per lot round turn on FX = 0.4 pip; $6 per lot on gold
(100 oz) = $0.06. Slippage is charged on both the entry fill and the exit fill (breakouts enter on stops).
Data is Dukascopy BID candles, so the cost also stands in for the short side's ask-side stops.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import lab
from .lab import Bars, DayCtx, stats
from .lab2 import X
from .portfolio import period
from .portfolio2 import SHORTLIST, maven

BASE = dict(lab.SPREAD)  # spread the research used: 0.8 / 1.2 pip, $0.30
COMM = {"EURUSD": 0.00004, "GBPUSD": 0.00004, "XAUUSD": 0.06}
SLIP = {"EURUSD": 0.00001, "GBPUSD": 0.00001, "XAUUSD": 0.10}  # per fill

SCENARIOS = {
    "gross (no costs)": lambda s: 0.0,
    "research (spread only)": lambda s: BASE[s],
    "realistic (spread+comm+slip)": lambda s: BASE[s] + COMM[s] + 2 * SLIP[s],
    "1.5x spread +comm+slip": lambda s: 1.5 * BASE[s] + COMM[s] + 2 * SLIP[s],
    "2x spread +comm+slip": lambda s: 2 * BASE[s] + COMM[s] + 2 * SLIP[s],
    "stress (2x spread, comm, 2x slip)": lambda s: 2 * BASE[s] + COMM[s] + 4 * SLIP[s],
}


def tstat(r):
    r = np.asarray(r)
    return float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))) if len(r) > 2 else float("nan")


def fmt(r):
    st = stats(r)
    return f"n={st['n']:4d} R/tr={st['r']:+.3f} tot={st['tot']:+7.1f} PF={st['pf']:.2f} DD={st['dd']:5.1f}R t={tstat(r):+.1f}"


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "1100"))
    syms = ("EURUSD", "GBPUSD", "XAUUSD")
    bars = {s: Bars(dukascopy.history(s, days)) for s in syms}
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    rows = []
    for scen, cost in SCENARIOS.items():
        for s in syms:
            lab.SPREAD[s] = cost(s)  # same dict object lab2/impulse use
        print(f"\n######## {scen}: " + ", ".join(f"{s} {lab.SPREAD[s]:.5g}" for s in syms))
        alltr = []
        for name, (ms, fn) in SHORTLIST.items():
            code = name.split()[0]
            sub = []
            for s in ms:
                tr = sorted(fn(bars[s], xs[s], dcs[s], s))
                sub += tr
                rows += [(scen, code, s, t, r) for t, r in tr]
                print(f"  {code} {s:7s} {fmt([r for _, r in tr])}")
            sub.sort()
            per = " | ".join(f"{p} {stats([r for t, r in sub if period(t) == p])['r']:+.3f}"
                             for p in ("holdout", "train", "test"))
            print(f"  {code} ALL     {fmt([r for _, r in sub])}   [{per}]")
            alltr += sub
        alltr.sort()
        print(f"  ALL4    ALL     {fmt([r for _, r in alltr])}")
        for code in ("S3",):
            tr = [(t, r) for c, cd, s, t, r in rows if c == scen and cd == code]
            for risk in (25, 15, 10):
                res = []
                for q0 in pd.date_range("2024-01-01", "2026-10-01", freq="QS", tz=lab.C.TZ):
                    br, bal, _ = maven([x for x in sorted(tr) if x[0] >= q0], risk / 5000)
                    res.append("BLOWN" if br else f"{bal - 5000:+.0f}")
                print(f"  Maven {code} at ${risk}: starts each quarter 2024-26 -> " + " ".join(res))
    for s in syms:
        lab.SPREAD[s] = BASE[s]
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows, columns=["scenario", "code", "symbol", "time", "r"])
    df.to_csv("results/cost_trades.csv", index=False)
    print("\nSUMMARY R/trade by strategy-market (rows) and scenario (columns)")
    df["sm"] = df.code + " " + df.symbol
    print(df.pivot_table(index="sm", columns="scenario", values="r", aggfunc="mean")
          [list(SCENARIOS)].round(3).to_string())
    print("\nR/trade by year, realistic costs")
    d = df[df.scenario == "realistic (spread+comm+slip)"].copy()
    d["year"] = pd.to_datetime(d.time, utc=True).dt.year
    print(d.pivot_table(index="sm", columns="year", values="r", aggfunc="mean").round(3).to_string())


if __name__ == "__main__":
    main()
