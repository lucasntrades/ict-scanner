"""Round 3: FROZEN candidate strategies (chosen from Nov 2025 - Dec 2026 results on 16 Dec 2026),
tested on the two earlier years they have never seen (holdout), then as a combined portfolio.

Periods
  HOLDOUT  data start (about Dec 2023) to 2025-11-01   <- never looked at when choosing
  TRAIN    2025-11-01 to 2026-07-01                    <- used to choose
  TEST     2026-07-01 onward                           <- first out-of-sample check
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from .lab import Bars, DayCtx, M, s_breakout, stats
from .lab2 import X, s_timed

HOLD_END = pd.Timestamp("2025-11-01", tz=C.TZ)
SPLIT = pd.Timestamp("2026-07-01", tz=C.TZ)
ALL = ("EURUSD", "GBPUSD", "XAUUSD")

CANDIDATES = {
    "C1 London breakout of 00-02 range, with daily trend (MA20), stop far side, exit 11:00":
        (ALL, lambda b, x, dc, s: s_breakout(b, dc, s, rng=(M("00:00"), M("02:00")), window=(M("02:00"), M("05:00")),
                                             tgt=None, stop_kind="far", exit_min=M("11:00"), trend="ma20")),
    "C2 London breakout of Asia 20-00 range, trend MA50, stop mid, exit 16:00":
        (ALL, lambda b, x, dc, s: s_breakout(b, dc, s, rng=(M("20:00"), M("00:00")), window=(M("02:00"), M("05:00")),
                                             tgt=None, stop_kind="mid", exit_min=M("16:00"), trend="ma50")),
    "C3 NY breakout of London 02-05 range, trend MA20, stop far, target 1.5R, exit 11:00":
        (ALL, lambda b, x, dc, s: s_breakout(b, dc, s, rng=(M("02:00"), M("05:00")), window=(M("07:00"), M("10:00")),
                                             tgt=1.5, stop_kind="far", exit_min=M("11:00"), trend="ma20")),
    "C4 NY opening range 07-08 breakout, trend MA50, stop mid, exit 15:00":
        (ALL, lambda b, x, dc, s: s_breakout(b, dc, s, rng=(M("07:00"), M("08:00")), window=(M("08:00"), M("11:00")),
                                             tgt=None, stop_kind="mid", exit_min=M("15:00"), trend="ma50")),
    "C5 Intraday momentum 08:00-16:00 with trend MA50, stop 0.5 daily ATR":
        (ALL, lambda b, x, dc, s: s_timed(b, x, dc, s, start=M("08:00"), end=M("16:00"), side_rule="mom", stop_atr=0.5, trend="ma50")),
}
PORTFOLIOS = {
    "P1 = C1 + C3 (one London, one NY trade per market per day)": ["C1", "C3"],
    "P2 = C1 + C3 + C5": ["C1", "C3", "C5"],
    "P3 = C2 + C4": ["C2", "C4"],
}


def period(t):
    return "holdout" if t < HOLD_END else "train" if t < SPLIT else "test"


def line(name, trades):
    out = []
    for p in ("holdout", "train", "test"):
        st = stats([r for t, r in trades if period(t) == p])
        out.append(f"{p}: n={st['n']} R/tr={st['r']:+.3f} tot={st['tot']:+.1f} PF={st['pf']:.2f} maxDD={st['dd']:.1f}R")
    return f"{name}\n    " + " | ".join(out)


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "1100"))
    frames = {s: dukascopy.history(s, days) for s in ALL}
    bars = {s: Bars(df) for s, df in frames.items()}
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    print(f"\nHoldout = before {HOLD_END:%Y-%m-%d} (never used to choose). Train = to {SPLIT:%Y-%m-%d}. Test = after.")
    print("R per trade after spread. maxDD = largest peak-to-trough drop in R.\n")
    trades = {}
    for name, (syms, fn) in CANDIDATES.items():
        code = name.split()[0]
        print(f"## {name}")
        alltr = []
        for s in syms:
            tr = fn(bars[s], xs[s], dcs[s], s)
            trades[(code, s)] = tr
            alltr += tr
            print("  " + line(s, sorted(tr)))
        print("  " + line("ALL MARKETS", sorted(alltr)))
        print()
    for pname, codes in PORTFOLIOS.items():
        tr = sorted(t for (c, s), v in trades.items() if c in codes for t in v)
        print("## " + line(pname, tr))
        # yearly and monthly summary
        df = pd.DataFrame(tr, columns=["t", "r"])
        df["year"] = df.t.dt.year
        print(df.groupby("year").r.agg(["count", "sum", "mean"]).round(2).to_string())
        m = df.set_index("t").r.resample("ME").sum()
        print(f"  months positive: {(m > 0).sum()} of {len(m)}; worst month {m.min():+.1f}R; best {m.max():+.1f}R; "
              f"trades/week {len(df) / max((df.t.max() - df.t.min()).days / 7, 1):.1f}")
        r = df.r.to_numpy()
        streak = mx = 0
        for v in r:
            streak = streak + 1 if v < 0 else 0
            mx = max(mx, streak)
        print(f"  longest losing streak: {mx} trades\n")
    os.makedirs("results", exist_ok=True)
    pd.DataFrame([(c, s, t, r) for (c, s), v in trades.items() for t, r in v], columns=["code", "symbol", "time", "r"]).to_csv("results/portfolio_trades.csv", index=False)


if __name__ == "__main__":
    main()
