"""Round 15 (23 Dec 2026): can smarter sizing make the live swing plan (A1-A3 gold, B indices) safer on Maven?

Same trades as the bot's swing alerts, only the size changes. Rules fixed before the run (no tuning):
  fixed     1 unit of risk every trade (today's plan)
  vol       size = ATR100 / ATR20 at entry, clipped 0.5..1.5 (smaller when the market is wilder than usual)
  switch    skip a strategy's trade while its own last 20 trades (taken or not) sum below 0R
  vol+sw    both
Judged on 12-month Maven windows ($100k, 0.75% per unit, 3% daily, 5% trailing): breach share and median P&L,
and on drawdown in R, split 2019-2023 vs 2024-2026. Pass = fewer breaches in both halves with median P&L
no more than 10% lower.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import widen
from .bigmove import H, fam_wbo2, fam_don, fam_pb, fam_wsw2, report_portfolio, maven

START = pd.Timestamp("2019-01-01", tz=C.TZ)
SPLIT = pd.Timestamp("2024-01-01", tz=C.TZ)
B_SYMS = ("USA500IDXUSD", "USATECHIDXUSD", "DEUIDXEUR")


def strategies(bars):
    g = bars.get("XAUUSD")
    out = {}
    if g is not None:
        out["A1"] = (g, fam_wbo2(g, "XAUUSD", 0.75, "fri", "w200"))
        out["A2"] = (g, fam_don(g, "XAUUSD", 20, 2.0, "chand", (1,)))
        out["A3"] = (g, fam_pb(g, "XAUUSD", 2.5, "T3", (1,)))
    for s in B_SYMS:
        if s in bars:
            out["B " + s] = (bars[s], fam_wsw2(bars[s], s, "fri", "w200", 1.0, 1, 3, 0.1, "fri"))
    return out


def atr_ratio(b: H):
    pc = np.r_[np.nan, b.dc[:-1]]
    tr = np.nanmax(np.vstack([b.dh - b.dl, np.abs(b.dh - pc), np.abs(b.dl - pc)]), axis=0)
    s = pd.Series(tr)
    return (s.rolling(100).mean() / s.rolling(20).mean()).shift(1).to_numpy()


def sized(strats, rule):
    rows = []
    for name, (b, trades) in strats.items():
        ratio = atr_ratio(b)
        pos = pd.Index(b.t)
        hist = []
        for t, r, *_ in sorted(trades, key=lambda x: x[0]):
            u = 1.0
            if rule in ("vol", "vol+sw"):
                q = ratio[b.di[pos.get_loc(t)]]
                u = float(np.clip(q, 0.5, 1.5)) if np.isfinite(q) else 1.0
            if rule in ("switch", "vol+sw") and len(hist) >= 20 and sum(hist[-20:]) < 0:
                u = 0.0
            hist.append(r)
            if t >= START and u > 0:
                rows.append((t, r * u, name))
    return sorted(rows)


def summary(rows, lo, hi):
    tr = [(t, r) for t, r, _ in rows if t >= lo and (hi is None or t < hi)]
    if not tr:
        return "no trades"
    s = pd.Series([r for _, r in tr])
    cum = s.cumsum()
    starts = pd.date_range(tr[0][0].normalize(), tr[-1][0] - pd.Timedelta(days=365), freq="MS")
    br, pnl = 0, []
    for st in starts:
        sub = [(t, r) for t, r in tr if st <= t < st + pd.Timedelta(days=365)]
        hit, bal = maven(sub, 0.0075)
        br += hit is not None
        pnl.append(bal - 100000)
    return (f"{len(s)} trades, total {s.sum():+.1f}R, avg {s.mean():+.3f}, maxDD {float((cum.cummax() - cum).max()):.1f}R, "
            f"Maven 12-mo windows {len(starts)}: breached {100 * br / max(len(starts), 1):.0f}%, "
            f"median P&L ${np.median(pnl) if pnl else float('nan'):,.0f}")


def main():
    print(__doc__)
    bars = {}
    for s in ("XAUUSD",) + B_SYMS:
        df = widen.load(s)
        if df is not None:
            bars[s] = H(df)
    strats = strategies(bars)
    for k, (_, tr) in strats.items():
        rs = [r for t, r, *_ in tr if t >= START]
        print(f"{k}: {len(rs)} trades since 2019, avg {np.mean(rs) if rs else float('nan'):+.3f}R")
    for rule in ("fixed", "vol", "switch", "vol+sw"):
        rows = sized(strats, rule)
        print(f"\n## {rule}")
        print(f"  2019-2023: {summary(rows, START, SPLIT)}")
        print(f"  2024-2026: {summary(rows, SPLIT, None)}")
        print(f"  all      : {summary(rows, START, None)}")
        if rule == "fixed":
            report_portfolio("fixed, whole plan", [(t, r) for t, r, _ in rows])


if __name__ == "__main__":
    main()
