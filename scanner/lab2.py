"""Strategy lab, round 2: the rest of the strategy catalog (strategy_catalog.md).

Same rules as lab.py: fixed 1R stop, results in R after spread, rank on TRAIN, judge on TEST.
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from . import config as C
from .lab import (Bars, DayCtx, SPREAD, SPLIT, M, atr, daily_from, end_of_day_index, label, rsi, run_trade,
                  session_range, stats, report, limit_trade)


class X:
    """Extra per-market arrays."""

    def __init__(self, b: Bars):
        self.b = b
        d = daily_from(b.df)
        self.d = d
        self.datr = atr(d).shift(1)
        self.atr_bar = pd.Series(b.tdate).map(self.datr).to_numpy()
        # first bar index at or after a minute-of-day, per trading date
        df = pd.DataFrame({"td": b.tdate, "m": b.minute, "i": np.arange(len(b.c))})
        self.by_day = {td: g for td, g in df.groupby("td")}
        pdh = d.high.shift(1)
        pdl = d.low.shift(1)
        self.pdh = pd.Series(b.tdate).map(pdh).to_numpy()
        self.pdl = pd.Series(b.tdate).map(pdl).to_numpy()
        self.h20 = pd.Series(b.tdate).map(d.high.rolling(20).max().shift(1)).to_numpy()
        self.l20 = pd.Series(b.tdate).map(d.low.rolling(20).min().shift(1)).to_numpy()

    def at(self, td, minute):
        g = self.by_day.get(td)
        if g is None:
            return None
        if minute >= 17 * 60:  # evening belongs to this trading date (17:00 onward = start)
            s = g[g.m >= minute]
        else:
            s = g[(g.m >= minute) & (g.m < 17 * 60)]
        return int(s.i.iloc[0]) if len(s) else None


def _trend(dc, td, kind):
    return dc.trend(td, kind)


# ---------------------------------------------------------------- ICT reversals

def s_level_sweep(b, x, dc, sym, level, window, tgt, cisd, trend, exit_min):
    """Sweep of previous-day or 20-day high/low, close back inside -> fade. Optional CISD confirmation:
    a close beyond the open of the last opposite-colour candle before the sweep extreme."""
    out = []
    hi_arr, lo_arr = (x.pdh, x.pdl) if level == "pd" else (x.h20, x.l20)
    for td, g in x.by_day.items():
        tr = _trend(dc, td, trend)
        if tr is None:
            continue
        idxs = g.i.to_numpy()
        mins = g.m.to_numpy()
        sel = idxs[(mins >= window[0]) & (mins < window[1])]
        if not len(sel):
            continue
        hh, ll = hi_arr[sel[0]], lo_arr[sel[0]]
        if np.isnan(hh):
            continue
        # skip if already taken before the window
        pre = idxs[idxs < sel[0]]
        if len(pre):
            if b.h[pre].max() > hh:
                hh = np.nan
            if b.l[pre].min() < ll:
                ll = np.nan
        ext_h, ext_l = -np.inf, np.inf
        for i in sel:
            ext_h, ext_l = max(ext_h, b.h[i]), min(ext_l, b.l[i])
            side = 0
            if not np.isnan(hh) and ext_h > hh:
                trig = b.c[i] < hh
                if cisd:
                    k = i
                    while k > sel[0] and b.c[k] < b.o[k]:
                        k -= 1
                    trig = trig and b.c[i] < b.o[k] and b.c[i] < b.o[i]
                if trig:
                    side, stop = -1, ext_h
            if not side and not np.isnan(ll) and ext_l < ll:
                trig = b.c[i] > ll
                if cisd:
                    k = i
                    while k > sel[0] and b.c[k] > b.o[k]:
                        k -= 1
                    trig = trig and b.c[i] > b.o[k] and b.c[i] > b.o[i]
                if trig:
                    side, stop = 1, ext_l
            if side and (tr == 0 or side == tr) and i + 1 < len(b.c):
                entry = b.o[i + 1]
                if (entry - stop) * side <= 0:
                    break
                target = entry + side * tgt * abs(entry - stop)
                r = run_trade(b, i + 1, side, entry, stop, target, end_of_day_index(b, i, exit_min), sym)
                if r is not None:
                    out.append((b.idx[i], r))
                break
    return out


def s_smt(bars, xs, dcs, sym, partner, window, tgt, trend, exit_min, lookback=24):
    """EURUSD/GBPUSD SMT: this market takes its 2h high while the partner fails to, then closes back -> short."""
    b, pb = bars[sym], bars[partner]
    x, dc = xs[sym], dcs[sym]
    pmap = pd.Series(np.arange(len(pb.c)), index=pb.idx)
    out = []
    for td, g in x.by_day.items():
        tr = _trend(dc, td, trend)
        if tr is None:
            continue
        sel = g.i.to_numpy()[(g.m.to_numpy() >= window[0]) & (g.m.to_numpy() < window[1])]
        for i in sel:
            if i < lookback + 2:
                continue
            j = pmap.get(b.idx[i])
            if j is None or j < lookback + 2:
                continue
            a_hi, a_lo = b.h[i - lookback:i - 1].max(), b.l[i - lookback:i - 1].min()
            p_hi, p_lo = pb.h[j - lookback:j - 1].max(), pb.l[j - lookback:j - 1].min()
            side = 0
            if b.h[i - 1] > a_hi and pb.h[j - 1] <= p_hi and b.c[i] < a_hi and b.c[i] < b.o[i]:
                side, stop = -1, max(b.h[i - 1], b.h[i])
            elif b.l[i - 1] < a_lo and pb.l[j - 1] >= p_lo and b.c[i] > a_lo and b.c[i] > b.o[i]:
                side, stop = 1, min(b.l[i - 1], b.l[i])
            if side and (tr == 0 or side == tr) and i + 1 < len(b.c):
                entry = b.o[i + 1]
                if (entry - stop) * side <= 0:
                    continue
                r = run_trade(b, i + 1, side, entry, stop, entry + side * tgt * abs(entry - stop),
                              end_of_day_index(b, i, exit_min), sym)
                if r is not None:
                    out.append((b.idx[i], r))
                break
    return out


def s_ifvg(b, x, dc, sym, window, tgt, trend, exit_min):
    """Inverse FVG: an FVG that price closes fully through flips; trade its first retest in the new direction."""
    out = []
    done = None
    open_gaps = []
    for i in range(3, len(b.c) - 1):
        # new gaps
        if b.l[i] > b.h[i - 2]:
            open_gaps.append([1, b.h[i - 2], b.l[i], i, False])
        elif b.h[i] < b.l[i - 2]:
            open_gaps.append([-1, b.h[i], b.l[i - 2], i, False])
        open_gaps = [gp for gp in open_gaps if i - gp[3] < 36]
        td = b.tdate[i]
        in_win = window[0] <= b.minute[i] < window[1]
        for gp in open_gaps:
            d, lo, hi, _, inv = gp
            if not inv:
                if (d > 0 and b.c[i] < lo) or (d < 0 and b.c[i] > hi):
                    gp[4] = True
                continue
            if not in_win or td == done:
                continue
            side = -d
            tr = _trend(dc, td, trend)
            if tr is None or (tr and side != tr):
                continue
            touched = (side < 0 and b.h[i] >= lo) or (side > 0 and b.l[i] <= hi)
            if touched:
                entry = lo if side < 0 else hi
                stop = hi if side < 0 else lo
                rng = abs(stop - entry)
                stop = stop + side * -1 * rng * 0.5  # a little room beyond the gap
                r = run_trade(b, i + 1, side, entry, stop, entry + side * tgt * abs(entry - stop),
                              end_of_day_index(b, i, exit_min), sym)
                done = td
                if r is not None:
                    out.append((b.idx[i], r))
                break
    return out


# ---------------------------------------------------------------- session / time effects

def s_timed(b, x, dc, sym, start, end, side_rule, stop_atr, trend):
    """Enter at a clock time, exit at another, stop = stop_atr x daily ATR. side_rule:
    'long', 'short', 'mom' (direction of move from 17:00 to start), 'rev' (opposite of that move),
    'pre' (opposite of the move in the hour before start: fix reversal)."""
    out = []
    for td in x.by_day:
        tr = _trend(dc, td, trend)
        if tr is None:
            continue
        i = x.at(td, start)
        j = x.at(td, end)
        if i is None or j is None or j <= i or np.isnan(x.atr_bar[i]):
            continue
        if side_rule == "long":
            side = 1
        elif side_rule == "short":
            side = -1
        else:
            if side_rule == "pre":
                k = x.at(td, start - 60)
                if k is None:
                    continue
                mv = b.o[i] - b.o[k]
                side = -int(np.sign(mv))
            else:
                k0 = x.by_day[td].i.iloc[0]
                mv = b.o[i] - b.o[k0]
                side = int(np.sign(mv)) * (1 if side_rule == "mom" else -1)
        if not side or (tr and side != tr):
            continue
        entry = b.o[i]
        stop = entry - side * stop_atr * x.atr_bar[i]
        r = run_trade(b, i, side, entry, stop, None, j - 1, sym)
        if r is not None:
            out.append((b.idx[i], r))
    return out


def s_london_close(b, x, dc, sym, thresh, tgt_frac, exit_min):
    """10:00 NY: if the move since 02:00 exceeds thresh x ATR, fade it toward tgt_frac retrace."""
    out = []
    for td in x.by_day:
        i0, i = x.at(td, M("02:00")), x.at(td, M("10:00"))
        if i0 is None or i is None or np.isnan(x.atr_bar[i]):
            continue
        mv = b.o[i] - b.o[i0]
        if abs(mv) < thresh * x.atr_bar[i]:
            continue
        side = -int(np.sign(mv))
        ext = b.h[i0:i].max() if side < 0 else b.l[i0:i].min()
        entry = b.o[i]
        stop = ext + (-side) * 0.1 * x.atr_bar[i]
        if (entry - stop) * side <= 0:
            continue
        target = entry + side * tgt_frac * abs(mv)
        r = run_trade(b, i, side, entry, stop, target, end_of_day_index(b, i, exit_min), sym)
        if r is not None:
            out.append((b.idx[i], r))
    return out


# ---------------------------------------------------------------- volatility / price action on H1 or daily

def resample(df, rule):
    shifted = df.copy()
    shifted.index = df.index + pd.Timedelta(hours=7)
    r = shifted.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    r.index = r.index - pd.Timedelta(hours=7)
    return r


def s_squeeze(b, sym, tf, n_sq, tgt):
    df = resample(b.df, tf)
    hb = Bars(df)
    mid = df.close.rolling(20).mean()
    sd = df.close.rolling(20).std()
    tr = pd.concat([df.high - df.low, (df.high - df.close.shift()).abs(), (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    kat = tr.rolling(20).mean()
    sq = ((mid + 2 * sd) < (mid + 1.5 * kat)) & ((mid - 2 * sd) > (mid - 1.5 * kat))
    sqn = sq.rolling(n_sq).sum().to_numpy()
    up, dn, md = (mid + 2 * sd).to_numpy(), (mid - 2 * sd).to_numpy(), mid.to_numpy()
    out = []
    i = 25
    while i < len(df) - 2:
        if sqn[i - 1] >= n_sq and not sq.iloc[i]:
            side = 1 if hb.c[i] > up[i] else -1 if hb.c[i] < dn[i] else 0
            if side:
                entry = hb.o[i + 1]
                stop = md[i]
                if (entry - stop) * side > 0:
                    r = run_trade(hb, i + 1, side, entry, stop, entry + side * tgt * abs(entry - stop), i + 30, sym)
                    if r is not None:
                        out.append((hb.idx[i], r))
                    i += 10
                    continue
        i += 1
    return out


def s_pattern(b, dc, sym, tf, kind, tgt, trend):
    """Engulfing / pin bar / 3-bar reversal / inside-bar breakout on tf bars, with optional daily trend."""
    df = resample(b.df, tf)
    hb = Bars(df)
    o, h, l, c = hb.o, hb.h, hb.l, hb.c
    rng = h - l
    out = []
    i = 3
    while i < len(c) - 2:
        side = 0
        if kind == "engulf":
            if c[i] > o[i] and c[i - 1] < o[i - 1] and c[i] >= o[i - 1] and o[i] <= c[i - 1]:
                side, stop = 1, min(l[i], l[i - 1])
            elif c[i] < o[i] and c[i - 1] > o[i - 1] and c[i] <= o[i - 1] and o[i] >= c[i - 1]:
                side, stop = -1, max(h[i], h[i - 1])
        elif kind == "pin" and rng[i] > 0:
            body_top, body_bot = max(o[i], c[i]), min(o[i], c[i])
            if (body_bot - l[i]) >= 0.66 * rng[i] and l[i] < l[i - 1] and l[i] < l[i - 2]:
                side, stop = 1, l[i]
            elif (h[i] - body_top) >= 0.66 * rng[i] and h[i] > h[i - 1] and h[i] > h[i - 2]:
                side, stop = -1, h[i]
        elif kind == "3bar":
            if l[i - 1] < l[i - 2] and l[i - 1] < l[i] and c[i] > h[i - 1]:
                side, stop = 1, l[i - 1]
            elif h[i - 1] > h[i - 2] and h[i - 1] > h[i] and c[i] < l[i - 1]:
                side, stop = -1, h[i - 1]
        elif kind == "inside":
            if h[i - 1] < h[i - 2] and l[i - 1] > l[i - 2]:
                if c[i] > h[i - 2]:
                    side, stop = 1, l[i - 1]
                elif c[i] < l[i - 2]:
                    side, stop = -1, h[i - 1]
        if side:
            tr = dc.trend(hb.tdate[i], trend)
            if tr is not None and (tr == 0 or tr == side):
                entry = o[i + 1]
                if (entry - stop) * side > 0:
                    r = run_trade(hb, i + 1, side, entry, stop, entry + side * tgt * abs(entry - stop), i + 24, sym)
                    if r is not None:
                        out.append((hb.idx[i], r))
                    i += 3
                    continue
        i += 1
    return out


def s_rsi_div(b, dc, sym, tf, tgt, trend, look=30):
    df = resample(b.df, tf)
    hb = Bars(df)
    r = rsi(df.close, 14).to_numpy()
    h, l, c, o = hb.h, hb.l, hb.c, hb.o
    out = []
    last_lo = last_hi = None
    i = 20
    while i < len(c) - 2:
        # confirmed swing at i-1 (3-bar fractal)
        j = i - 1
        side = 0
        if l[j] < l[j - 1] and l[j] < l[i]:
            if last_lo is not None and j - last_lo < look and l[j] < l[last_lo] and r[j] > r[last_lo] and r[j] < 40:
                side, stop = 1, l[j]
            last_lo = j
        elif h[j] > h[j - 1] and h[j] > h[i]:
            if last_hi is not None and j - last_hi < look and h[j] > h[last_hi] and r[j] < r[last_hi] and r[j] > 60:
                side, stop = -1, h[j]
            last_hi = j
        if side:
            tr = dc.trend(hb.tdate[i], trend)
            if tr is not None and (tr == 0 or tr == side):
                entry = o[i + 1]
                if (entry - stop) * side > 0:
                    rr = run_trade(hb, i + 1, side, entry, stop, entry + side * tgt * abs(entry - stop), i + 30, sym)
                    if rr is not None:
                        out.append((hb.idx[i], rr))
        i += 1
    return out


def s_daily2(d, sym, kind, p1, p2, stop_atr):
    """Daily: tsmom (sign of p1-day return, hold p2 days), ibs (IBS<p1/100 with 100-day MA up, exit p2 days or
    close>prev high), nr7 (stop-entry breakout of an NR-p1 day, exit same day close)."""
    a = atr(d).to_numpy()
    o, h, l, c = d.open.to_numpy(), d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    idx = d.index
    ma = d.close.rolling(100).mean().to_numpy()
    out = []
    i = max(p1, 20) + 1
    n = len(c)
    while i < n - 1:
        if np.isnan(a[i]):
            i += 1
            continue
        if kind == "nr":
            rngs = h[i - p1 + 1:i + 1] - l[i - p1 + 1:i + 1]
            if (h[i] - l[i]) <= rngs.min() + 1e-12:
                m = i + 1
                up, dn = h[i], l[i]
                side = 1 if h[m] > up and not (l[m] < dn) else -1 if l[m] < dn and not (h[m] > up) else 0
                if side:
                    entry = up if side > 0 else dn
                    stop = dn if side > 0 else up
                    risk = abs(entry - stop)
                    res = side * (c[m] - entry) / risk
                    res = max(res, -1.0)
                    out.append((idx[i].tz_localize(C.TZ), res - SPREAD[sym] / risk))
                i += 2
                continue
            i += 1
            continue
        side = 0
        if kind == "tsmom":
            side = int(np.sign(c[i] - c[i - p1]))
        elif kind == "ibs" and h[i] > l[i] and not np.isnan(ma[i]):
            ibs = (c[i] - l[i]) / (h[i] - l[i])
            side = 1 if (ibs < p1 / 100 and c[i] > ma[i]) else -1 if (ibs > 1 - p1 / 100 and c[i] < ma[i]) else 0
        if not side:
            i += 1
            continue
        entry = o[i + 1]
        stop = entry - side * stop_atr * a[i]
        risk = abs(entry - stop)
        res = None
        for m in range(i + 1, min(i + 1 + p2, n)):
            if (side > 0 and l[m] <= stop) or (side < 0 and h[m] >= stop):
                res = -1
                break
            if kind == "ibs" and ((side > 0 and c[m] > h[m - 1]) or (side < 0 and c[m] < l[m - 1])):
                res = side * (c[m] - entry) / risk
                break
        if res is None:
            m = min(i + p2, n - 1)
            res = side * (c[m] - entry) / risk
        out.append((idx[i].tz_localize(C.TZ), res - SPREAD[sym] / risk))
        i = m + 1
    return out


# ---------------------------------------------------------------- grid

KZ = {"London": (M("02:00"), M("05:00")), "NYAM": (M("07:00"), M("11:00"))}


def variants():
    for level, (wn, w), tgt, cisd, tr in itertools.product(("pd", "20d"), KZ.items(), (1.0, 2.0, 3.0), (False, True), ("none", "ma20", "ma50")):
        yield ("sweep", dict(level=level, window=w, tgt=tgt, cisd=cisd, trend=tr, exit_min=M("16:00")))
    for (wn, w), tgt, tr in itertools.product(KZ.items(), (1.0, 2.0, 3.0), ("none", "ma20", "ma50")):
        yield ("smt", dict(window=w, tgt=tgt, trend=tr, exit_min=M("16:00")))
        yield ("ifvg", dict(window=w, tgt=tgt, trend=tr, exit_min=M("16:00")))
    # time effects (fix reversal, Breedon-Ranaldo, gold Asia drift, intraday momentum)
    timed = [
        ("fix-rev 11:00 NY", M("11:00"), M("13:00"), "pre"),
        ("fix-rev 11:00 NY, 3h", M("11:00"), M("14:00"), "pre"),
        ("pre-fix 10:00-11:00 momentum", M("10:00"), M("11:00"), "mom"),
        ("Europe hours short", M("02:00"), M("07:00"), "short"),
        ("Europe hours long", M("02:00"), M("07:00"), "long"),
        ("US hours long", M("08:00"), M("12:00"), "long"),
        ("US hours short", M("08:00"), M("12:00"), "short"),
        ("Asia long", M("18:00"), M("02:00"), "long"),
        ("Asia short", M("18:00"), M("02:00"), "short"),
        ("intraday momentum 08-16", M("08:00"), M("16:00"), "mom"),
        ("intraday reversal 08-16", M("08:00"), M("16:00"), "rev"),
        ("intraday momentum 10-15", M("10:00"), M("15:00"), "mom"),
        ("London momentum 02-07", M("02:00"), M("07:00"), "mom"),
    ]
    for nm, st, en, rule in timed:
        for sa, tr in itertools.product((0.5, 1.0), ("none", "ma20", "ma50")):
            yield ("timed", dict(start=st, end=en, side_rule=rule, stop_atr=sa, trend=tr, _name=nm))
    for th, tf in itertools.product((0.5, 0.75, 1.0), (0.3, 0.5)):
        yield ("lclose", dict(thresh=th, tgt_frac=tf, exit_min=M("13:00")))
    for tf, nsq, tgt in itertools.product(("1h", "4h"), (5, 10), (1.0, 2.0, 3.0)):
        yield ("squeeze", dict(tf=tf, n_sq=nsq, tgt=tgt))
    for tf, kind, tgt, tr in itertools.product(("1h", "4h"), ("engulf", "pin", "3bar", "inside"), (1.0, 2.0), ("none", "ma20", "ma50")):
        yield ("pattern", dict(tf=tf, kind=kind, tgt=tgt, trend=tr))
    for tf, tgt, tr in itertools.product(("1h", "4h"), (1.0, 2.0, 3.0), ("none", "ma20", "ma50")):
        yield ("rsidiv", dict(tf=tf, tgt=tgt, trend=tr))
    for p1, p2 in ((20, 5), (20, 10), (60, 10), (60, 20)):
        for sa in (2.0, 3.0):
            yield ("tsmom", dict(kind="tsmom", p1=p1, p2=p2, stop_atr=sa))
    for p1, p2 in ((20, 5), (10, 5)):
        for sa in (1.5, 3.0):
            yield ("ibs", dict(kind="ibs", p1=p1, p2=p2, stop_atr=sa))
    for p1 in (4, 7):
        yield ("nr", dict(kind="nr", p1=p1, p2=1, stop_atr=1.0))


def run_variant(fam, prm, bars, xs, dcs, sym):
    b, x, dc = bars[sym], xs[sym], dcs[sym]
    prm = {k: v for k, v in prm.items() if not k.startswith("_")}
    if fam == "sweep":
        return s_level_sweep(b, x, dc, sym, **prm)
    if fam == "smt":
        if sym == "XAUUSD":
            return []
        return s_smt(bars, xs, dcs, sym, "GBPUSD" if sym == "EURUSD" else "EURUSD", **prm)
    if fam == "ifvg":
        return s_ifvg(b, x, dc, sym, **prm)
    if fam == "timed":
        return s_timed(b, x, dc, sym, **prm)
    if fam == "lclose":
        return s_london_close(b, x, dc, sym, **prm)
    if fam == "squeeze":
        return s_squeeze(b, sym, **prm)
    if fam == "pattern":
        return s_pattern(b, dc, sym, **prm)
    if fam == "rsidiv":
        return s_rsi_div(b, dc, sym, **prm)
    if fam in ("tsmom", "ibs", "nr"):
        return s_daily2(dc.d, sym, **prm)
    raise ValueError(fam)


def name_of(fam, prm):
    if "_name" in prm:
        return f"timed {prm['_name']} stop={prm['stop_atr']}ATR trend={prm['trend']}"
    return label(fam, prm)


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "400"))
    frames = {s: dukascopy.history(s, days) for s in C.SYMBOLS}
    bars = {s: Bars(df) for s, df in frames.items()}
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    rows = []
    t0 = time.time()
    vs = list(variants())
    print(f"{len(vs)} variants x {len(bars)} markets", flush=True)
    for k, (fam, prm) in enumerate(vs):
        name = name_of(fam, prm)
        for sym in bars:
            try:
                trades = run_variant(fam, prm, bars, xs, dcs, sym)
            except Exception as e:
                print(f"error {name} {sym}: {e}")
                continue
            tr = [r for t, r in trades if t < SPLIT]
            te = [r for t, r in trades if t >= SPLIT]
            a, b_ = stats(tr), stats(te)
            rows.append(dict(family=fam, variant=name, symbol=sym,
                             n_train=a["n"], r_train=a["r"], tot_train=a["tot"], pf_train=a["pf"], dd_train=a["dd"],
                             n_test=b_["n"], r_test=b_["r"], tot_test=b_["tot"], pf_test=b_["pf"], dd_test=b_["dd"]))
        if k % 50 == 0:
            print(f"{k}/{len(vs)} done ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    res.to_csv("results/lab2.csv", index=False)
    report(res)


if __name__ == "__main__":
    main()
