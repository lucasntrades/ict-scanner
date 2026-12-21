"""Round 13: time-of-day drift ("seasonality") on 17 markets (21 Dec 2026).

Question: do some markets reliably rise or fall in the same hours of the day (e.g. the gold "night and day"
effect, index overnight drift), enough to pay costs? None of the earlier rounds tested pure time windows.

Trade = enter at the open of NY hour h0 on a weekday, exit at the open L hours later (L = 1..8), long or short,
optionally only in the direction of the 200-day trend. Costs: 1.5x spread + commission (+ financing if the
window crosses the 17:00 NY roll). Measured in units of the 20-day ATR, then re-simulated with a real stop.

Honesty (fixed before the run): TRAIN < 2021, VAL 2021 .. 2023-12-09, TEST from 2023-12-10.
Pick = positive in TRAIN and VAL, >= 100 trades in each, t-stat >= 3 on TRAIN+VAL, at most 3 non-overlapping
windows per market. TEST is judged once. Control = the average of every window with the same market, side and
length in TEST, so plain drift (indices going up) doesn't count as an edge.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config as C
from . import widen
from .bigmove import H, SPREAD, COMM, SWAP, SWAPF, IDX, sim, report_portfolio

SYMS = ("EURUSD", "GBPUSD", "XAUUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY") + IDX + (
    "XAGUSD", "LIGHTCMDUSD", "BTCUSD")
TRAIN_END = pd.Timestamp("2021-01-01", tz=C.TZ)
VAL_END = pd.Timestamp("2023-12-10", tz=C.TZ)
LENS = range(1, 9)
FILTERS = ("none", "trend")
STOP_ATR = 1.0


def windows(b: H, sym):
    """Yield (h0, L, side, filt, entry idx, exit idx, units) for every variant, vectorised."""
    t = b.t
    hour = t.hour.to_numpy()
    dow = t.dayofweek.to_numpy()
    pos = pd.Index(t)
    d = b.di
    atr = np.r_[np.nan, b.atr[:-1]][d]
    trend = np.sign(np.r_[np.nan, (b.dc - b.sma200)[:-1]][d])
    for L in LENS:
        j = pos.get_indexer(t + pd.Timedelta(hours=L))
        ok = (j >= 0) & (dow < 5) & np.isfinite(atr) & (atr > 0)
        jj = np.where(ok, j, 0)
        move = b.o[jj] - b.o
        nights = np.where(ok, d[jj] - d, 0)
        cost = 1.5 * SPREAD[sym] + COMM[sym] + (SWAP[sym] + SWAPF.get(sym, 0.0) * b.o) * nights
        for h0 in range(24):
            m = ok & (hour == h0)
            for side, filt in itertools.product((1, -1), FILTERS):
                mm = m & (trend == side) if filt == "trend" else m
                idx = np.where(mm)[0]
                if len(idx) < 50:
                    continue
                u = (side * move[idx] - cost[idx]) / atr[idx]
                yield h0, L, side, filt, idx, jj[idx], u


def tstat(u):
    return float(u.mean() / (u.std(ddof=1) / np.sqrt(len(u)))) if len(u) > 2 and u.std() > 0 else 0.0


def main():
    syms = [s for s in SYMS if widen.load(s) is not None]
    print(__doc__)
    picks_all, tests = [], []
    for sym in syms:
        b = H(widen.load(sym))
        tt = b.t
        per = np.where(tt < TRAIN_END, 0, np.where(tt < VAL_END, 1, 2))
        rows, ctrl = [], {}
        for h0, L, side, filt, idx, ex, u in windows(b, sym):
            p = per[idx]
            tr, va, te = u[p == 0], u[p == 1], u[p == 2]
            rows.append(dict(h0=h0, L=L, side=side, filt=filt, idx=idx, ex=ex,
                             n_tr=len(tr), m_tr=tr.mean() if len(tr) else np.nan,
                             n_va=len(va), m_va=va.mean() if len(va) else np.nan,
                             t_tv=tstat(u[p < 2]), n_te=len(te), m_te=te.mean() if len(te) else np.nan))
            ctrl.setdefault((side, L, filt), []).append(te.mean() if len(te) else np.nan)
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        ok = df[(df.n_tr >= 100) & (df.n_va >= 100) & (df.m_tr > 0) & (df.m_va > 0) & (df.t_tv >= 3)]
        ok = ok.sort_values("t_tv", ascending=False)
        chosen = []
        for _, r in ok.iterrows():
            hrs = {(r.h0 + k) % 24 for k in range(r.L)}
            if any(hrs & {(c.h0 + k) % 24 for k in range(c.L)} for c in chosen):
                continue
            chosen.append(r)
            if len(chosen) == 3:
                break
        print(f"\n## {sym}: {len(df)} windows tested, {len(ok)} pass TRAIN+VAL, picked {len(chosen)}"
              f" | all windows TEST median {df.m_te.median():+.3f} ATR")
        for r in chosen:
            c = float(np.nanmean(ctrl[(r.side, r.L, r.filt)]))
            trades = []
            for i, j in zip(r.idx, r.ex):
                if b.t[i] < VAL_END:
                    continue
                s = sim(b, sym, i, r.side, b.o[i] - r.side * STOP_ATR * b.atr[b.di[i] - 1], j - 1)
                if s:
                    trades.append(s)
            rs = np.array([x[1] for x in trades])
            name = f"{sym} {'long' if r.side > 0 else 'short'} {r.h0:02d}:00+{r.L}h NY {r.filt}"
            passed = bool(len(rs) >= 60 and r.m_te > 0 and r.m_te > c + 0.01 and rs.mean() > 0)
            print(f"  {name}: TRAIN {r.n_tr} {r.m_tr:+.3f} | VAL {r.n_va} {r.m_va:+.3f} | t={r.t_tv:.1f} | "
                  f"TEST {r.n_te} {r.m_te:+.3f} ATR vs control {c:+.3f} | with {STOP_ATR} ATR stop "
                  f"{len(rs)} trades {rs.mean() if len(rs) else float('nan'):+.3f}R | {'PASS' if passed else 'fail'}")
            picks_all.append(name)
            if passed:
                tests.append((name, trades))
    print(f"\n# Summary: {len(picks_all)} windows picked on 2016-2023, {len(tests)} held up in TEST (2023-12 to now).")
    for name, trades in tests:
        report_portfolio(name, trades)
    if tests:
        report_portfolio("All passing windows together", [x for _, tr in tests for x in tr])


if __name__ == "__main__":
    main()
