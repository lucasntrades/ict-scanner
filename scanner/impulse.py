"""Round 4: 'catch the move' = impulse continuation.

Idea (from Lucas's 16 Dec gold drop, 08:00-08:17 NY, -$27 in 17 min, with the daily trend down,
through the London low): when price makes a fast move of at least TH x daily ATR over K five-minute bars,
in the direction of the daily trend, and closes beyond an obvious level (the day's extreme so far, or
yesterday's high/low), join it.

This idea was formed AFTER seeing the data, so it is judged on all three periods equally
(holdout 2023-25, train, test): it must make money in each, on most markets, with positive neighbours.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from . import config as C
from .lab import Bars, DayCtx, M, run_trade, limit_trade, end_of_day_index, stats
from .lab2 import X
from .portfolio import HOLD_END, SPLIT, ALL, period

WINDOWS = {"london 02-05": (M("02:00"), M("05:00")), "ny 07-11": (M("07:00"), M("11:00")), "02-11": (M("02:00"), M("11:00"))}
KS = (3, 6)
THS = (0.12, 0.2, 0.3)
BRKS = ("none", "dayx", "pdhl")
TRENDS = ("none", "ma20", "ma50")
ENTRIES = ("mkt", "half")
TGTS = (2.0, None)
EXIT = M("16:00")


def signals(b: Bars, x: X, k, th, win, brk):
    """Per trading date: list of (i, side, origin) impulse bars in the window, in time order."""
    n = len(b.c)
    mv = np.full(n, np.nan)
    mv[k - 1:] = b.c[k - 1:] - b.o[: n - k + 1]
    hi_k = pd.Series(b.h).rolling(k).max().to_numpy()
    lo_k = pd.Series(b.l).rolling(k).min().to_numpy()
    td = pd.Series(b.tdate)
    # day extreme so far, excluding the impulse bars themselves
    dmax = pd.Series(b.h).groupby(td.values).cummax().groupby(td.values).shift(k).to_numpy()
    dmin = pd.Series(b.l).groupby(td.values).cummin().groupby(td.values).shift(k).to_numpy()
    inwin = (b.minute >= win[0]) & (b.minute < win[1])
    big = np.abs(mv) >= th * x.atr_bar
    cand = np.nonzero(inwin & big & ~np.isnan(mv))[0]
    out = {}
    for i in cand:
        side = 1 if mv[i] > 0 else -1
        if brk == "dayx":
            lv = dmax[i] if side > 0 else dmin[i]
            if np.isnan(lv) or (b.c[i] - lv) * side <= 0:
                continue
        elif brk == "pdhl":
            lv = x.pdh[i] if side > 0 else x.pdl[i]
            if np.isnan(lv) or (b.c[i] - lv) * side <= 0:
                continue
        origin = lo_k[i] if side > 0 else hi_k[i]
        out.setdefault(b.tdate[i], []).append((i, side, origin))
    return out


def run(b, dc, sym, sig, trend, entry, tgt):
    res = []
    for tdt, lst in sig.items():
        tr = dc.trend(tdt, trend)
        if tr is None:
            continue
        for i, side, origin in lst:
            if tr and side != tr:
                continue
            if i + 1 >= len(b.c):
                break
            last = end_of_day_index(b, i, EXIT)
            if entry == "mkt":
                e = b.o[i + 1]
                if (e - origin) * side <= 0:
                    break
                t = e + side * tgt * abs(e - origin) if tgt else None
                r = run_trade(b, i + 1, side, e, origin, t, last, sym)
            else:
                e = b.c[i] - 0.5 * (b.c[i] - origin)
                t = e + side * tgt * abs(e - origin) if tgt else None
                r = limit_trade(b, i + 1, side, e, origin, t, min(i + 12, last), last, sym)
            if r is not None:
                res.append((b.idx[i], r))
            break  # one trade per market per day per variant
    return res


def summ(tr):
    out = {}
    for p in ("holdout", "train", "test"):
        out[p] = stats([r for t, r in tr if period(t) == p])
    return out


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "1100"))
    bars = {s: Bars(dukascopy.history(s, days)) for s in ALL}
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    for s, b in bars.items():
        print(f"{s}: {b.idx[0]:%Y-%m-%d} to {b.idx[-1]:%Y-%m-%d %H:%M}, {len(b.c)} bars")
    rows = []
    trades = {}
    for wname, k, th, brk in itertools.product(WINDOWS, KS, THS, BRKS):
        sigs = {s: signals(bars[s], xs[s], k, th, WINDOWS[wname], brk) for s in ALL}
        for trend, entry, tgt in itertools.product(TRENDS, ENTRIES, TGTS):
            name = f"{wname} | {k * 5}min move >= {th} ATR | break {brk} | trend {trend} | entry {entry} | tgt {tgt or 'exit 16:00'}"
            allt = []
            row = dict(name=name, w=wname, k=k, th=th, brk=brk, trend=trend, entry=entry, tgt=tgt)
            for s in ALL:
                tr = run(bars[s], dcs[s], s, sigs[s], trend, entry, tgt)
                trades[(name, s)] = tr
                allt += tr
                ss = summ(tr)
                for p in ss:
                    row[f"{s}_{p}"] = ss[p]["r"]
                    row[f"{s}_{p}_n"] = ss[p]["n"]
            ss = summ(allt)
            for p in ss:
                row[f"ALL_{p}"] = ss[p]["r"]
                row[f"ALL_{p}_n"] = ss[p]["n"]
                row[f"ALL_{p}_dd"] = ss[p]["dd"]
                row[f"ALL_{p}_tot"] = ss[p]["tot"]
            rows.append(row)
        print(f"done {wname} k={k} th={th} brk={brk}", flush=True)
    df = pd.DataFrame(rows)
    ps = ("holdout", "train", "test")
    df["worst"] = df[[f"ALL_{p}" for p in ps]].min(axis=1)
    df["mkts_pos"] = sum(((df[[f"{s}_{p}" for p in ps]] > 0).all(axis=1)).astype(int) for s in ALL)
    ok = (df[[f"ALL_{p}_n" for p in ps]] >= 40).all(axis=1)
    print(f"\n{len(df)} variants. Positive in all 3 periods (all markets pooled): {(df.worst > 0)[ok].sum()} of {ok.sum()} with n>=40 each.")
    for col in ("w", "k", "th", "brk", "trend", "entry", "tgt"):
        print(f"\nShare positive in all 3 periods by {col}:")
        print(df[ok].groupby(df[col].astype(str)).worst.apply(lambda v: f"{(v > 0).mean():.0%} of {len(v)}").to_string())
    top = df[ok].sort_values("worst", ascending=False).head(30)
    print("\nTop 30 by worst-period R/trade (all markets):")
    for _, r in top.iterrows():
        print(f"\n{r['name']}\n   " + " | ".join(
            f"{p}: n={r[f'ALL_{p}_n']} R/tr={r[f'ALL_{p}']:+.3f} tot={r[f'ALL_{p}_tot']:+.1f} DD={r[f'ALL_{p}_dd']:.1f}" for p in ps)
            + "\n   per market (holdout/train/test R/tr): " + "  ".join(
            f"{s} {r[f'{s}_holdout']:+.2f}/{r[f'{s}_train']:+.2f}/{r[f'{s}_test']:+.2f}" for s in ALL)
            + f"  | markets positive in all 3: {r['mkts_pos']}")
    print("\nBest per market (gold only, worst period):")
    g = df[(df[[f"XAUUSD_{p}_n" for p in ps]] >= 25).all(axis=1)].copy()
    g["gw"] = g[[f"XAUUSD_{p}" for p in ps]].min(axis=1)
    for _, r in g.sort_values("gw", ascending=False).head(10).iterrows():
        print(f"  {r['name']}: " + " / ".join(f"{r[f'XAUUSD_{p}']:+.2f} (n={r[f'XAUUSD_{p}_n']})" for p in ps))
    print("\nWould the top 5 have fired on gold, 16 Dec 2026?")
    for name in top.name.head(5):
        hits = [(t, r) for t, r in trades[(name, "XAUUSD")] if t.date() == pd.Timestamp("2026-12-16").date()]
        print(f"  {name}: {hits}")
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/impulse_grid.csv", index=False)


if __name__ == "__main__":
    main()
