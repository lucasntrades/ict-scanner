"""Round 14 (22 Dec 2026): when should an intraday trade move its stop to breakeven?

Prompted by Lucas: several trades went to breakeven, then price ran on to his take-profit.
Same entries, different stop management, so only the exit rule changes. 2016-2026 M5, EURUSD/GBPUSD/XAUUSD.

Entries (fixed before the run):
  sweep    ICT-style: London 02-05 NY sweeps the Asia range (19-00) or NY 07-10 sweeps the London range (02-05),
           a 5-min bar closes back inside within 6 bars -> enter against the sweep, stop beyond the sweep extreme.
  break    with-trend breakout of the same ranges (trend = prior close vs 20-day average), stop at range middle.
  random   coin-flip side at 03:00 and 08:30 NY, stop beyond the last 12 bars' extreme (pure exit-rule control).
Every trade closes by 11:30 NY. Costs: 1.5x spread + commission.

Management: none | be@1R | be@1.5R | be@2R | half off at 1R + be | half off at 1R, stop stays |
            trail behind 5-min swing points after +1R | be@1R but stop at -0.1R ("be minus") ... with 2R and 3R targets.
"Regret" = share of breakeven exits where price went on to the target before 11:30.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from . import lab, widen
from .lab import Bars, DayCtx, session_range, end_of_day_index

SYMS = ("EURUSD", "GBPUSD", "XAUUSD")
COMM = {"EURUSD": 4e-5, "GBPUSD": 4e-5, "XAUUSD": 0.06}
CUT = 11 * 60 + 30
MGMT = ("none", "be1", "be1.5", "be2", "half1_be", "half1", "swing1", "be1_minus")
PERIODS = (("2016-20", None, "2021-01-01"), ("2021-23", "2021-01-01", "2024-01-01"), ("2024-26", "2024-01-01", None))


def entries(b: Bars, dc: DayCtx, sym):
    out = []  # (i, side, stop, kind)
    asia = session_range(b, 19 * 60, 0)
    lon = session_range(b, 2 * 60, 5 * 60)
    n = len(b.c)
    rng = np.random.default_rng(13)
    tdates = pd.Index(b.tdate)
    starts = pd.Series(np.arange(n)).groupby(b.tdate).min()
    for td, i0 in starts.items():
        if b.dow[i0] > 4:
            continue
        tr = dc.trend(td, "ma20")
        for rngs, w0, w1 in ((asia, 2 * 60, 5 * 60), (lon, 7 * 60, 10 * 60)):
            if td not in rngs:
                continue
            hi, lo, last = rngs[td]
            mid = (hi + lo) / 2
            done = set()
            j = last + 1
            while j < n and b.tdate[j] == td and b.minute[j] < w1:
                if b.minute[j] < w0:
                    j += 1
                    continue
                for side, lvl in ((-1, hi), (1, lo)):  # sweep: side is the trade direction
                    if ("s", side) in done:
                        continue
                    if (side < 0 and b.h[j] > lvl) or (side > 0 and b.l[j] < lvl):
                        ext = b.h[j] if side < 0 else b.l[j]
                        for k in range(j, min(j + 6, n - 1)):
                            ext = max(ext, b.h[k]) if side < 0 else min(ext, b.l[k])
                            if (side < 0 and b.c[k] < lvl) or (side > 0 and b.c[k] > lvl):
                                out.append((k + 1, side, ext - side * lab.SPREAD[sym], "sweep"))
                                break
                        done.add(("s", side))
                if tr and ("b", tr) not in done:
                    if (tr > 0 and b.c[j] > hi) or (tr < 0 and b.c[j] < lo):
                        out.append((j + 1, tr, mid, "break"))
                        done.add(("b", tr))
                j += 1
        for mm in (3 * 60, 8 * 60 + 30):
            k = i0
            while k < n and b.tdate[k] == td and b.minute[k] != mm:
                k += 1
            if k < n and b.tdate[k] == td and k >= 12:
                side = 1 if rng.random() < 0.5 else -1
                st = b.l[k - 12:k].min() if side > 0 else b.h[k - 12:k].max()
                out.append((k, side, st - side * lab.SPREAD[sym], "random"))
    return out


def sim(b: Bars, sym, i, side, stop, tgt_r, mg):
    """Returns (R after costs, exit kind) or None. Stop checked before target in a bar; stop moves apply next bar."""
    n = len(b.c)
    if i >= n:
        return None
    e = b.o[i]
    risk = side * (e - stop)
    if not risk > lab.MIN_RISK[sym]:
        return None
    last = end_of_day_index(b, i, CUT)
    if b.minute[i] > CUT and b.minute[i] < 17 * 60:
        return None
    tgt = e + side * tgt_r * risk
    trig = {"be1": 1.0, "be1.5": 1.5, "be2": 2.0, "half1_be": 1.0, "swing1": 1.0, "be1_minus": 1.0}.get(mg)
    st, banked, size, moved, half_done = stop, 0.0, 1.0, False, False
    res, kind = None, "time"
    for m in range(i, min(last, n - 1) + 1):
        hit_stop = b.l[m] <= st if side > 0 else b.h[m] >= st
        if hit_stop:
            px = (min(b.o[m], st) if side > 0 else max(b.o[m], st)) if m > i else st
            res = banked + size * side * (px - e) / risk
            kind = "be" if moved else "stop"
            break
        fav_px = b.h[m] if side > 0 else b.l[m]
        if side * (fav_px - tgt) >= 0:
            res, kind = banked + size * tgt_r, "target"
            break
        fav = side * (fav_px - e) / risk
        if mg in ("half1", "half1_be") and not half_done and fav >= 1.0:
            banked, size, half_done = 0.5, 0.5, True
        if trig is not None and fav >= trig:
            if mg == "be1_minus":
                new = e - side * 0.1 * risk
            else:
                new = e
            if side * (new - st) > 0:
                st, moved = new, True
        if mg == "swing1" and moved and m >= 2:
            k = m - 1
            if side > 0 and b.l[k] < b.l[k - 1] and b.l[k] < b.l[m]:
                st = max(st, b.l[k] - lab.SPREAD[sym])
            if side < 0 and b.h[k] > b.h[k - 1] and b.h[k] > b.h[m]:
                st = min(st, b.h[k] + lab.SPREAD[sym])
    if res is None:
        m = min(last, n - 1)
        res = banked + size * side * (b.c[m] - e) / risk
    regret = False
    if kind == "be":
        for q in range(m + 1, min(last, n - 1) + 1):
            if side * ((b.h[q] if side > 0 else b.l[q]) - tgt) >= 0:
                regret = True
                break
            if side * ((b.l[q] if side > 0 else b.h[q]) - stop) <= 0:
                break
    cost = (1.5 * lab.SPREAD[sym] + COMM[sym]) / risk
    return b.idx[i], res - cost, kind, regret


def main():
    print(__doc__)
    rows = []
    for sym in SYMS:
        df = widen.load(sym)
        if df is None:
            continue
        b = Bars(df)
        dc = DayCtx(b)
        ents = entries(b, dc, sym)
        print(f"{sym}: {len(ents)} entries", flush=True)
        for i, side, stop, kind in ents:
            for T in (2, 3):
                for mg in MGMT:
                    if mg == "be2" and T == 2:
                        continue
                    r = sim(b, sym, i, side, stop, T, mg)
                    if r:
                        rows.append((sym, kind, T, mg, r[0], r[1], r[2], r[3]))
    d = pd.DataFrame(rows, columns=["sym", "entry", "T", "mg", "t", "r", "exit", "regret"])
    d["t"] = pd.to_datetime(d.t, utc=True)
    for name, lo, hi in PERIODS:
        m = pd.Series(True, index=d.index)
        if lo:
            m &= d.t >= pd.Timestamp(lo, tz="UTC")
        if hi:
            m &= d.t < pd.Timestamp(hi, tz="UTC")
        d.loc[m, "per"] = name

    def table(g, title):
        print(f"\n## {title}")
        s = g.groupby(["T", "mg"]).agg(n=("r", "size"), avg=("r", "mean"), win=("r", lambda x: (x > 0.05).mean()),
                                       be=("exit", lambda x: (x == "be").mean()),
                                       regret=("regret", "sum"), tgt=("exit", lambda x: (x == "target").mean()))
        s["regret"] = s.regret / (s.be * s.n).replace(0, np.nan)
        pp = g.pivot_table(index=["T", "mg"], columns="per", values="r", aggfunc="mean")
        s = s.join(pp)
        dd = []
        for key, gg in g.sort_values("t").groupby(["T", "mg"]):
            c = gg.r.cumsum()
            dd.append((key, float((c.cummax() - c).max())))
        s["maxDD"] = pd.Series(dict(dd)).reindex(s.index).values
        print(s.round(3).to_string())

    for kind in ("sweep", "break", "random"):
        table(d[d.entry == kind], f"All 3 markets, {kind} entries")
        for sym in SYMS:
            table(d[(d.entry == kind) & (d.sym == sym)], f"{sym} {kind}")


if __name__ == "__main__":
    main()
