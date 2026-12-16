"""Round 5: the shortlist that survived the 2023-25 holdout, combined, plus a Maven account check.

Note: picking which markets each strategy runs on used the holdout results, so these numbers are
optimistic. The honest next step is forward-testing on live alerts.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from .lab import Bars, DayCtx, M, s_breakout, stats
from .lab2 import X, s_timed
from .impulse import signals, run as irun
from .portfolio import period, line

SHORTLIST = {
    "S1 London breakout of 00-02 range with trend (MA20)": (("EURUSD", "GBPUSD"),
        lambda b, x, dc, s: s_breakout(b, dc, s, rng=(M("00:00"), M("02:00")), window=(M("02:00"), M("05:00")),
                                       tgt=None, stop_kind="far", exit_min=M("11:00"), trend="ma20")),
    "S2 London breakout of Asia 20-00 range with trend (MA50)": (("GBPUSD", "XAUUSD"),
        lambda b, x, dc, s: s_breakout(b, dc, s, rng=(M("20:00"), M("00:00")), window=(M("02:00"), M("05:00")),
                                       tgt=None, stop_kind="mid", exit_min=M("16:00"), trend="ma50")),
    "S3 Gold intraday momentum 08-16 with trend (MA50)": (("XAUUSD",),
        lambda b, x, dc, s: s_timed(b, x, dc, s, start=M("08:00"), end=M("16:00"), side_rule="mom", stop_atr=0.5, trend="ma50")),
    "S4 Impulse through yesterday's high/low with trend (MA20), 02-11, 2R": (("EURUSD", "GBPUSD", "XAUUSD"),
        lambda b, x, dc, s: irun(b, dc, s, signals(b, x, 3, 0.12, (M("02:00"), M("11:00")), "pdhl"), "ma20", "mkt", 2.0)),
}


def maven(tr, risk_pct, start=5000.0, daily=0.03, trail=0.05):
    """Walk trades in time order at fixed % risk of the starting balance. Return (breached?, final, worst dd $)."""
    bal = peak = start
    risk = start * risk_pct
    day = None
    day_start = bal
    for t, r in tr:
        d = t.tz_convert("UTC").date()
        if d != day:
            day, day_start = d, bal
        bal += r * risk
        peak = max(peak, bal)
        if bal < peak - trail * start or bal < day_start - daily * start:
            return True, bal, t
    return False, bal, None


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "1100"))
    syms = ("EURUSD", "GBPUSD", "XAUUSD")
    bars = {s: Bars(dukascopy.history(s, days)) for s in syms}
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    alltr = []
    rows = []
    for name, (ms, fn) in SHORTLIST.items():
        print(f"## {name}")
        sub = []
        for s in ms:
            tr = sorted(fn(bars[s], xs[s], dcs[s], s))
            sub += tr
            rows += [(name.split()[0], s, t, r) for t, r in tr]
            print("  " + line(s, tr))
        print("  " + line("COMBINED", sorted(sub)) + "\n")
        alltr += sub
    alltr.sort()
    print("## WHOLE SHORTLIST\n  " + line("ALL", alltr))
    df = pd.DataFrame(alltr, columns=["t", "r"])
    df["year"] = df.t.dt.year
    print(df.groupby("year").r.agg(["count", "sum", "mean"]).round(2).to_string())
    m = df.set_index("t").r.resample("ME").sum()
    print(f"  months positive: {(m > 0).sum()} of {len(m)}; worst month {m.min():+.1f}R; best {m.max():+.1f}R; "
          f"trades/week {len(df) / max((df.t.max() - df.t.min()).days / 7, 1):.1f}")
    q = df.set_index("t").r.resample("QE").sum()
    print("  quarters:", " ".join(f"{i:%Y-%m}:{v:+.0f}" for i, v in q.items()))
    st = stats(df.r.tolist())
    print(f"  overall n={st['n']} R/tr={st['r']:+.3f} total={st['tot']:+.1f}R maxDD={st['dd']:.1f}R")
    print("\nMaven 1-Step $5k check (3% daily, 5% trailing), starting at each quarter, fixed risk per trade:")
    for rp in (0.0025, 0.001, 0.0005):
        res = []
        for q0 in pd.date_range("2024-01-01", "2026-10-01", freq="QS", tz=C.TZ):
            tr = [(t, r) for t, r in alltr if t >= q0]
            br, bal, when = maven(tr, rp)
            res.append("BLOWN" if br else f"ok {bal - 5000:+.0f}$")
        print(f"  risk {rp:.2%} (${5000 * rp:.0f}): " + ", ".join(res))
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows, columns=["code", "symbol", "time", "r"]).to_csv("results/shortlist_trades.csv", index=False)


if __name__ == "__main__":
    main()
