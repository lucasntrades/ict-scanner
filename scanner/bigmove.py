"""Round 10: "1-2 big trades a week" search (18 Dec 2026).

Lucas's brief: no need to trade every session; 1-2 trades a week that catch good moves, across 3-4 funded accounts.
So this looks only at slow, higher-timeframe setups (daily / weekly levels) with wide stops and 2-5R targets,
tested on 8 markets, 2016 to Dec 2026, on 1-hour bars built from the M5 history (stop checked before target in a bar).

Families (all decided before running, see README of this round in the thread):
  DON  daily Donchian breakout (trend following), ATR stop, fixed target or ATR chandelier trail
  WSW  previous-week high/low sweep and close back inside Mon-Wed (ICT weekly profile reversal)
  WBO  previous-week high/low breakout continuation Mon-Wed
  MON  Monday range breakout Tue-Wed
  PB   daily trend pullback (RSI2 extreme inside a trend)
  NR7  daily NR7 breakout

Costs: 1.5x typical spread + Maven commission ($4/lot FX, $6/lot gold) + a rough swap charge per night held.

Honesty: periods TRAIN 2016-2020, VAL 2021 to 2023-12-09, TEST 2023-12-10 onward. Selections use TRAIN+VAL only.
Also a walk-forward: every year, each (family, market) uses the variant that was best on all EARLIER years only.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from . import config as C
from . import lab, widen

SYMS = ("EURUSD", "GBPUSD", "XAUUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY")
TRAIN_END = pd.Timestamp(os.environ.get("TRAIN_END", "2021-01-01"), tz=C.TZ)
RECENT = widen.RECENT
COMM = {"EURUSD": 4e-5, "GBPUSD": 4e-5, "AUDUSD": 4e-5, "USDCAD": 4e-5,
        "USDJPY": 0.006, "EURJPY": 0.006, "GBPJPY": 0.006, "XAUUSD": 0.06}
SWAP = {"EURUSD": 5e-5, "GBPUSD": 6e-5, "AUDUSD": 4e-5, "USDCAD": 5e-5,
        "USDJPY": 0.006, "EURJPY": 0.006, "GBPJPY": 0.008, "XAUUSD": 0.30}
SPREAD = dict(lab.SPREAD)
MINR = {s: 2 * v for s, v in lab.MIN_RISK.items()}
# Round 11 markets (Maven lists US500, US100, US30, GER, UK100, JAP225, silver, WTI, BTC). Index CFDs: no commission,
# financing charged as a fraction of price per night (SWAPF, ~6%/yr), spreads on the cautious side.
NEWM = {  # spread, min risk, commission, swap fraction per night
    "USA500IDXUSD": (0.6, 4.0, 0, 1.7e-4), "USATECHIDXUSD": (2.0, 15.0, 0, 1.7e-4), "USA30IDXUSD": (3.0, 40.0, 0, 1.7e-4),
    "DEUIDXEUR": (2.0, 20.0, 0, 1.4e-4), "GBRIDXGBP": (1.5, 10.0, 0, 1.6e-4), "JPNIDXJPY": (10.0, 50.0, 0, 1.0e-4),
    "XAGUSD": (0.03, 0.06, 0.06, 1.0e-4), "LIGHTCMDUSD": (0.05, 0.15, 0, 1.5e-4), "BTCUSD": (40.0, 300.0, 0, 5.0e-4)}
SWAPF = {}
for _s, (_sp, _mr, _cm, _sw) in NEWM.items():
    SPREAD[_s], MINR[_s], COMM[_s], SWAP[_s], SWAPF[_s] = _sp, _mr, _cm, 0.0, _sw
SIDES = {"both": (1, -1), "long": (1,), "short": (-1,)}


class H:
    """1-hour bars plus forex-day (17:00 NY roll) and week indexes."""

    def __init__(self, m5: pd.DataFrame):
        h = m5.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        self.t = h.index
        self.o, self.h, self.l, self.c = (h[k].to_numpy() for k in ("open", "high", "low", "close"))
        self.n = len(h)
        ny_hour = h.index.hour.to_numpy()
        ny_dow = h.index.dayofweek.to_numpy()
        sh = h.index.tz_localize(None) + pd.Timedelta(hours=7)
        dkey = sh.normalize()
        self.di, days = pd.factorize(dkey, sort=True)
        self.nd = len(days)
        self.sdow = days.dayofweek.to_numpy()
        g = pd.DataFrame({"h": self.h, "l": self.l, "c": self.c, "i": np.arange(self.n)}).groupby(self.di)
        self.dh = g.h.max().to_numpy()
        self.dl = g.l.min().to_numpy()
        self.dc = g.c.last().to_numpy()
        self.dstart = g.i.min().to_numpy()
        self.dend = g.i.max().to_numpy()
        pc = np.r_[np.nan, self.dc[:-1]]
        tr = np.nanmax(np.vstack([self.dh - self.dl, np.abs(self.dh - pc), np.abs(self.dl - pc)]), axis=0)
        self.atr = pd.Series(tr).rolling(20).mean().to_numpy()
        dcs = pd.Series(self.dc)
        self.sma20 = dcs.rolling(20).mean().to_numpy()
        self.sma50 = dcs.rolling(50).mean().to_numpy()
        self.sma100 = dcs.rolling(100).mean().to_numpy()
        self.sma200 = dcs.rolling(200).mean().to_numpy()
        self.sma5 = dcs.rolling(5).mean().to_numpy()
        self.dmonth = days.month.to_numpy()
        d = dcs.diff()
        up = d.clip(lower=0).rolling(2).mean()
        dn = (-d.clip(upper=0)).rolling(2).mean()
        self.rsi2 = (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).to_numpy()
        # weeks (Sunday 17:00 NY to Friday close)
        wk = pd.PeriodIndex(days, freq="W-SUN")
        self.dweek, weeks = pd.factorize(wk, sort=True)
        self.wi = self.dweek[self.di]
        self.nw = len(weeks)
        gw = pd.DataFrame({"h": self.dh, "l": self.dl}).groupby(self.dweek)
        self.wh = gw.h.max().to_numpy()
        self.wl = gw.l.min().to_numpy()
        ok = ~((ny_dow == 4) & (ny_hour >= 16)) & (ny_dow != 5)
        idx = np.arange(self.n)
        s = pd.Series(np.where(ok, idx, -1)).groupby(self.wi).max()
        last = pd.Series(idx).groupby(self.wi).max()
        self.fri = np.where(s.to_numpy() >= 0, s.to_numpy(), last.to_numpy())
        ok3 = ok & ~((ny_dow == 4) | ((ny_dow == 3) & (ny_hour >= 16)))
        s3 = pd.Series(np.where(ok3, idx, -1)).groupby(self.wi).max()
        self.thu = np.where(s3.to_numpy() >= 0, s3.to_numpy(), self.fri)
        self.wdays = [np.where(self.dweek == w)[0] for w in range(self.nw)]


def sim(b: H, sym, i, side, stop, last, tgt_r=None, tgt_px=None, be=None, trail=None):
    """Enter at open of bar i. Returns (time, R after costs, exit bar) or None."""
    if i >= b.n or last < i:
        return None
    e = b.o[i]
    risk = side * (e - stop)
    if not risk > MINR[sym]:
        return None
    tgt = e + side * tgt_r * risk if tgt_r else tgt_px
    if tgt is not None and side * (tgt - e) <= 0.2 * risk:
        return None
    st, best = stop, e
    px, m = None, last
    for m in range(i, min(last, b.n - 1) + 1):
        if side > 0:
            if b.l[m] <= st:
                px = min(b.o[m], st) if m > i else st
                break
            if tgt is not None and b.h[m] >= tgt:
                px = max(b.o[m], tgt) if m > i else tgt
                break
            best = max(best, b.h[m])
        else:
            if b.h[m] >= st:
                px = max(b.o[m], st) if m > i else st
                break
            if tgt is not None and b.l[m] <= tgt:
                px = min(b.o[m], tgt) if m > i else tgt
                break
            best = min(best, b.l[m])
        fav = side * (best - e)
        if be is not None and fav >= be * risk:
            st = max(st, e) if side > 0 else min(st, e)
        if trail is not None and fav >= trail[0] * risk:
            ts = best - side * trail[1] * risk
            st = max(st, ts) if side > 0 else min(st, ts)
    if px is None:
        m = min(last, b.n - 1)
        px = b.c[m]
    nights = int(b.di[m] - b.di[i])
    cost = (1.5 * SPREAD[sym] + COMM[sym] + (SWAP[sym] + SWAPF.get(sym, 0.0) * e) * nights) / risk
    return (b.t[i], side * (px - e) / risk - cost, m, side)


def _trend(b, d, side, mode):
    if mode == "none":
        return True
    if np.isnan(b.sma50[d]):
        return False
    up = b.dc[d] > b.sma50[d]
    return (up if side > 0 else not up) if mode == "with" else (not up if side > 0 else up)


def _exit_args(ex, risk_atr=None):
    if ex == "fri" or ex == "time":
        return {}
    if ex == "trail":
        return {"trail": (1.0, 1.0)}
    if ex == "chand":
        return {"trail": (0.0, 1.0)}
    if ex.startswith("T"):
        return {"tgt_r": float(ex[1:])}
    raise ValueError(ex)


def fam_don(b, sym, N, k, ex, sides=(1, -1)):
    out, busy = [], -1
    for d in range(max(N, 100), b.nd - 1):
        for side in sides:
            lvl = b.dh[d - N:d].max() if side > 0 else b.dl[d - N:d].min()
            if side * (b.dc[d] - lvl) <= 0 or np.isnan(b.atr[d]):
                continue
            i = b.dstart[d + 1]
            if i <= busy:
                continue
            last = b.dend[min(d + 20, b.nd - 1)]
            r = sim(b, sym, i, side, b.o[i] - side * k * b.atr[d], last, **_exit_args(ex))
            if r:
                out.append(r)
                busy = r[2]
    return out


def fam_wsw(b, sym, ex, trend, depth=1.0, sides=(-1, 1)):
    out, busy = [], -1
    for w in range(1, b.nw):
        pwh, pwl = b.wh[w - 1], b.wl[w - 1]
        for side in sides:  # -1: sweep of PWH then short; +1: sweep of PWL then long
            lvl = pwh if side < 0 else pwl
            ext, swept = None, False
            for d in b.wdays[w]:
                if b.sdow[d] > 2 or d == 0:
                    break
                atr = b.atr[d - 1]
                if np.isnan(atr):
                    break
                done = False
                for m in range(b.dstart[d], b.dend[d] + 1):
                    if side < 0 and b.h[m] > lvl:
                        swept, ext = True, max(ext or b.h[m], b.h[m])
                    if side > 0 and b.l[m] < lvl:
                        swept, ext = True, min(ext or b.l[m], b.l[m])
                    if swept and side * (b.c[m] - lvl) > 0:
                        done = True
                        if abs(ext - lvl) <= depth * atr and m + 1 > busy and _trend(b, d - 1, side, trend):
                            args = _exit_args(ex) if ex != "opp" else {"tgt_px": pwl if side < 0 else pwh}
                            r = sim(b, sym, m + 1, side, ext - side * 0.1 * atr, b.fri[w], **args)
                            if r:
                                out.append(r)
                                busy = r[2]
                        break
                if done:
                    break
    return out


def _trend2(b, d, side, mode):
    if mode == "none":
        return True
    ma = b.sma50 if mode == "w50" else b.sma200
    if np.isnan(ma[d]):
        return False
    up = b.dc[d] > ma[d]
    return up if side > 0 else not up


def fam_wsw2(b, sym, ex, trend, depth, side, maxday, buf, exitday):
    """Round 12: weekly sweep-and-reclaim with every knob exposed (one side)."""
    out, busy = [], -1
    for w in range(1, b.nw):
        lvl = b.wl[w - 1] if side > 0 else b.wh[w - 1]
        ext, swept = None, False
        for d in b.wdays[w]:
            if b.sdow[d] > maxday or d == 0:
                break
            atr = b.atr[d - 1]
            if np.isnan(atr):
                break
            done = False
            for m in range(b.dstart[d], b.dend[d] + 1):
                if side < 0 and b.h[m] > lvl:
                    swept, ext = True, max(b.h[m] if ext is None else ext, b.h[m])
                if side > 0 and b.l[m] < lvl:
                    swept, ext = True, min(b.l[m] if ext is None else ext, b.l[m])
                if swept and side * (b.c[m] - lvl) > 0:
                    done = True
                    if abs(ext - lvl) <= depth * atr and m + 1 > busy and _trend2(b, d - 1, side, trend):
                        last = b.fri[w] if exitday == "fri" else b.thu[w]
                        if ex == "opp":
                            args = {"tgt_px": b.wh[w - 1] if side > 0 else b.wl[w - 1]}
                        elif ex in ("fri", "thu"):
                            args = {}
                        else:
                            args = _exit_args(ex)
                        r = sim(b, sym, m + 1, side, ext - side * buf * atr, max(last, m + 1), **args)
                        if r:
                            out.append(r)
                            busy = r[2]
                    break
            if done:
                break
    return out


def fam_wbo(b, sym, k, ex, trend, sides=(1, -1)):
    out, busy = [], -1
    for w in range(1, b.nw):
        for side in sides:
            lvl = b.wh[w - 1] if side > 0 else b.wl[w - 1]
            done = False
            for d in b.wdays[w]:
                if b.sdow[d] > 2 or d == 0 or done:
                    break
                atr = b.atr[d - 1]
                if np.isnan(atr):
                    break
                for m in range(b.dstart[d], b.dend[d] + 1):
                    if side * (b.c[m] - lvl) > 0:
                        done = True
                        if m + 1 > busy and _trend(b, d - 1, side, trend):
                            i = m + 1
                            if i < b.n:
                                r = sim(b, sym, i, side, b.o[i] - side * k * atr, b.fri[w], **_exit_args(ex))
                                if r:
                                    out.append(r)
                                    busy = r[2]
                        break
    return out


def fam_wbo2(b, sym, k, ex, trend):
    """Long-only weekly breakout with a 50/200-day trend filter option."""
    out, busy = [], -1
    for w in range(1, b.nw):
        lvl = b.wh[w - 1]
        done = False
        for d in b.wdays[w]:
            if b.sdow[d] > 2 or d == 0 or done:
                break
            atr = b.atr[d - 1]
            if np.isnan(atr):
                break
            for m in range(b.dstart[d], b.dend[d] + 1):
                if b.c[m] > lvl:
                    done = True
                    if m + 1 > busy and m + 1 < b.n and _trend2(b, d - 1, 1, trend):
                        r = sim(b, sym, m + 1, 1, b.o[m + 1] - k * atr, b.fri[w], **_exit_args(ex))
                        if r:
                            out.append(r)
                            busy = r[2]
                    break
    return out


def fam_mon(b, sym, ex, be):
    out, busy = [], -1
    for w in range(1, b.nw):
        ds = [d for d in b.wdays[w] if b.sdow[d] <= 2]
        if not ds or b.sdow[ds[0]] != 0 or ds[0] == 0:
            continue
        d0 = ds[0]
        mh, ml, atr = b.dh[d0], b.dl[d0], b.atr[d0 - 1]
        if np.isnan(atr) or not 0.3 * atr <= mh - ml <= 1.5 * atr:
            continue
        fired = False
        for d in ds[1:]:
            for m in range(b.dstart[d], b.dend[d] + 1):
                side = 1 if b.c[m] > mh else -1 if b.c[m] < ml else 0
                if side:
                    fired = True
                    if m + 1 > busy:
                        r = sim(b, sym, m + 1, side, ml if side > 0 else mh, b.fri[w], be=be, **_exit_args(ex))
                        if r:
                            out.append(r)
                            busy = r[2]
                    break
            if fired:
                break
    return out


def fam_pb(b, sym, k, ex, sides=(1, -1)):
    out, busy = [], -1
    for d in range(100, b.nd - 1):
        if np.isnan(b.sma100[d]) or np.isnan(b.atr[d]):
            continue
        up = b.dc[d] > b.sma100[d] and b.sma20[d] > b.sma100[d]
        dn = b.dc[d] < b.sma100[d] and b.sma20[d] < b.sma100[d]
        side = 1 if up and b.rsi2[d] < 10 else -1 if dn and b.rsi2[d] > 90 else 0
        if not side or side not in sides:
            continue
        i = b.dstart[d + 1]
        if i <= busy:
            continue
        r = sim(b, sym, i, side, b.o[i] - side * k * b.atr[d], b.dend[min(d + 10, b.nd - 1)], **_exit_args(ex))
        if r:
            out.append(r)
            busy = r[2]
    return out


def fam_nr7(b, sym, ex, trend):
    out, busy = [], -1
    rng = b.dh - b.dl
    for d in range(100, b.nd - 2):
        if rng[d] > rng[d - 6:d].min():
            continue
        fired = False
        for dd in (d + 1, d + 2):
            for m in range(b.dstart[dd], b.dend[dd] + 1):
                side = 1 if b.c[m] > b.dh[d] else -1 if b.c[m] < b.dl[d] else 0
                if side:
                    fired = True
                    if m + 1 > busy and _trend(b, d, side, trend):
                        last = b.fri[b.wi[m]] if ex == "fri" else b.dend[min(dd + 5, b.nd - 1)]
                        r = sim(b, sym, m + 1, side, b.dl[d] if side > 0 else b.dh[d], max(last, m + 1), **_exit_args(ex))
                        if r:
                            out.append(r)
                            busy = r[2]
                    break
            if fired:
                break
    return out


def fam_tom(b, sym, k, hold):
    """Turn of month: long from the open of the last trading day of the month for `hold` days of the new month."""
    out, busy = [], -1
    for d in range(100, b.nd - 1 - hold):
        if b.dmonth[d + 1] == b.dmonth[d] or np.isnan(b.atr[d - 1]):
            continue
        i = b.dstart[d]
        if i <= busy:
            continue
        r = sim(b, sym, i, 1, b.o[i] - k * b.atr[d - 1], b.dend[d + hold])
        if r:
            out.append(r)
            busy = r[2]
    return out


def fam_conn(b, sym, thr, k, sides=(1,)):
    """Connors RSI(2): with the 200-day trend, buy an RSI2 < thr close, exit at the first close above the 5-day SMA."""
    out, busy = [], -1
    for d in range(200, b.nd - 1):
        if np.isnan(b.sma200[d]) or np.isnan(b.atr[d]):
            continue
        side = 1 if b.dc[d] > b.sma200[d] and b.rsi2[d] < thr else -1 if b.dc[d] < b.sma200[d] and b.rsi2[d] > 100 - thr else 0
        if not side or side not in sides:
            continue
        i = b.dstart[d + 1]
        if i <= busy:
            continue
        d2 = d + 1
        while d2 < min(d + 10, b.nd - 1) and side * (b.dc[d2] - b.sma5[d2]) <= 0:
            d2 += 1
        r = sim(b, sym, i, side, b.o[i] - side * k * b.atr[d], b.dend[d2])
        if r:
            out.append(r)
            busy = r[2]
    return out


def fam_rnd(b, sym, k, ex, hold_days=None):
    """CONTROL: long at the first bar of every week, no setup at all. Same stop/exit styles as the real families."""
    out, busy = [], -1
    for w in range(1, b.nw):
        d = b.wdays[w][0]
        if d == 0 or np.isnan(b.atr[d - 1]):
            continue
        i = b.dstart[d]
        if i <= busy:
            continue
        last = b.fri[w] if hold_days is None else b.dend[min(d + hold_days, b.nd - 1)]
        r = sim(b, sym, i, 1, b.o[i] - k * b.atr[d - 1], last, **_exit_args(ex))
        if r:
            out.append(r)
            busy = r[2]
    return out


def variants():
    v = []
    for N, k, ex in itertools.product((20, 55), (2.0, 3.0), ("T3", "T5", "chand")):
        v.append(("DON", f"N{N} k{k} {ex}", lambda b, s, N=N, k=k, ex=ex: fam_don(b, s, N, k, ex)))
    for ex, tr in itertools.product(("T2", "T3", "T5", "opp", "fri"), ("none", "with", "against")):
        v.append(("WSW", f"{ex} {tr}", lambda b, s, ex=ex, tr=tr: fam_wsw(b, s, ex, tr)))
    for k, ex, tr in itertools.product((0.75, 1.5), ("T2", "T3", "T5", "fri", "trail"), ("none", "with")):
        v.append(("WBO", f"k{k} {ex} {tr}", lambda b, s, k=k, ex=ex, tr=tr: fam_wbo(b, s, k, ex, tr)))
    for ex, be in itertools.product(("T1.5", "T2", "T3", "fri"), (None, 1.0)):
        v.append(("MON", f"{ex} be{be}", lambda b, s, ex=ex, be=be: fam_mon(b, s, ex, be)))
    for k, ex in itertools.product((1.5, 2.5), ("T1", "T2", "T3")):
        v.append(("PB", f"k{k} {ex}", lambda b, s, k=k, ex=ex: fam_pb(b, s, k, ex)))
    for ex, tr in itertools.product(("T2", "T3", "T5", "fri"), ("none", "with")):
        v.append(("NR7", f"{ex} {tr}", lambda b, s, ex=ex, tr=tr: fam_nr7(b, s, ex, tr)))
    if os.environ.get("ROUND") == "12":
        v = []
        for side, tr, depth, maxday, buf, ex in itertools.product(
                (1, -1), ("none", "w50", "w200"), (0.5, 1.0, 2.0, 99.0), (1, 2, 3), (0.1, 0.3),
                ("fri", "thu", "T2", "T3", "trail")):
            exitday = "thu" if ex == "thu" else "fri"
            nm = f"{'L' if side > 0 else 'S'} {tr} d{depth:g} D{maxday} b{buf:g} {ex}"
            v.append(("SW2", nm, lambda b, s, side=side, tr=tr, depth=depth, maxday=maxday, buf=buf, ex=ex,
                      exitday=exitday: fam_wsw2(b, s, ex if ex != "thu" else "fri", tr, depth, side, maxday, buf, exitday)))
        for k, ex, tr in itertools.product((0.75, 1.5), ("fri", "T3"), ("none", "w50", "w200")):
            v.append(("WBOL2", f"k{k} {ex} {tr}", lambda b, s, k=k, ex=ex, tr=tr: fam_wbo2(b, s, k, ex, tr)))
        return v
    if os.environ.get("ROUND", "10") == "11":
        for N, k, ex in itertools.product((20, 55), (2.0, 3.0), ("T3", "chand")):
            v.append(("DONL", f"N{N} k{k} {ex}", lambda b, s, N=N, k=k, ex=ex: fam_don(b, s, N, k, ex, (1,))))
        for ex, tr in itertools.product(("T2", "T3", "opp", "fri"), ("none", "with")):
            v.append(("WSWL", f"{ex} {tr}", lambda b, s, ex=ex, tr=tr: fam_wsw(b, s, ex, tr, sides=(1,))))
        for k, ex in itertools.product((0.75, 1.5), ("T2", "T3", "fri", "trail")):
            v.append(("WBOL", f"k{k} {ex}", lambda b, s, k=k, ex=ex: fam_wbo(b, s, k, ex, "none", (1,))))
        for k, ex in itertools.product((1.5, 2.5), ("T1", "T2", "T3")):
            v.append(("PBL", f"k{k} {ex}", lambda b, s, k=k, ex=ex: fam_pb(b, s, k, ex, (1,))))
        for k, hold in itertools.product((2.0, 3.0), (3, 5)):
            v.append(("TOM", f"k{k} hold{hold}", lambda b, s, k=k, hold=hold: fam_tom(b, s, k, hold)))
        for k in (0.75, 1.5):
            v.append(("RNDL", f"k{k} fri", lambda b, s, k=k: fam_rnd(b, s, k, "fri")))
        v.append(("RNDL", "k2.0 chand 20d", lambda b, s: fam_rnd(b, s, 2.0, "chand", 20)))
        v.append(("RNDL", "k2.5 T3 10d", lambda b, s: fam_rnd(b, s, 2.5, "T3", 10)))
        for thr, k, sd in itertools.product((5, 10), (2.0, 3.0, 5.0), ("long", "both")):
            v.append(("CONN", f"rsi<{thr} k{k} {sd}", lambda b, s, thr=thr, k=k, sd=sd: fam_conn(b, s, thr, k, SIDES[sd])))
    return v


def per(tr, lo=None, hi=None):
    rs = [r for t, r, *_ in tr if (lo is None or t >= lo) and (hi is None or t < hi)]
    return len(rs), (float(np.mean(rs)) if rs else float("nan"))


def maven(tr, risk_pct, start=100000.0, daily=0.03, trail=0.05):
    """Closed-trade walk at fixed % of start. Returns (breached at, final balance)."""
    bal = peak = start
    risk = start * risk_pct
    day, day_start = None, bal
    for t, r in tr:
        dd = t.tz_convert("UTC").date()
        if dd != day:
            day, day_start = dd, bal
        bal += r * risk
        peak = max(peak, bal)
        if bal < peak - trail * start or bal < day_start - daily * start:
            return t, bal
    return None, bal


def report_portfolio(name, trades, lo=None):
    tr = sorted((t, r) for t, r, *_ in trades if lo is None or t >= lo)
    if not tr:
        print(f"{name}: no trades")
        return
    s = pd.Series([r for _, r in tr], index=pd.DatetimeIndex([t for t, _ in tr]))
    weeks = (s.index[-1] - s.index[0]).days / 7
    wk = s.groupby(s.index.tz_convert("UTC").tz_localize(None).to_period("W")).sum()
    print(f"\n### {name}: {len(s)} trades over {weeks:.0f} weeks = {len(s) / max(weeks, 1):.2f}/week, "
          f"avg {s.mean():+.3f}R, total {s.sum():+.1f}R, win {100 * (s > 0).mean():.0f}%, "
          f"R per week {s.sum() / max(weeks, 1):+.2f}, worst week {wk.min():+.1f}R, best week {wk.max():+.1f}R")
    print(s.groupby(s.index.year).agg(["count", "sum", "mean"]).round(2).to_string())
    cum = s.cumsum()
    print(f"  max drawdown {float((cum.cummax() - cum).max()):.1f}R")
    for rp in (0.0025, 0.005, 0.0075, 0.01):
        # 12-month windows starting each month
        starts = pd.date_range(s.index[0].normalize(), s.index[-1] - pd.Timedelta(days=365), freq="MS")
        br, pnl = 0, []
        for st in starts:
            sub = [(t, r) for t, r in tr if st <= t < st + pd.Timedelta(days=365)]
            hit, bal = maven(sub, rp)
            br += hit is not None
            pnl.append(bal - 100000)
        print(f"  $100k at {rp * 100:.2f}% risk: 12-month windows {len(starts)}, breached {br} "
              f"({100 * br / max(len(starts), 1):.0f}%), median 12-month P&L ${np.median(pnl):,.0f}, "
              f"= ${np.median(pnl) * 0.8 / 52:,.0f}/week after 80% split per account" if starts.size else "")


IDX = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "GBRIDXGBP", "JPNIDXJPY")


def main12(bars, V):
    """Robustness report: marginal effect of each knob, pooled over the index group and over gold."""
    P = [("p19_21", pd.Timestamp("2019-01-01", tz=C.TZ), pd.Timestamp("2022-01-01", tz=C.TZ)),
         ("p22_23", pd.Timestamp("2022-01-01", tz=C.TZ), RECENT), ("p24_26", RECENT, None)]
    rows, keep = [], {}
    for fam, name, fn in V:
        for s, b in bars.items():
            tr = [x for x in fn(b, s) if x[0] >= P[0][1]]
            keep[(fam, name, s)] = tr
            row = dict(fam=fam, var=name, sym=s, n=len(tr), m=float(np.mean([x[1] for x in tr])) if tr else np.nan)
            for nm, lo, hi in P:
                row["n_" + nm], row[nm] = per(tr, lo, hi)
            yr = pd.Series([x[1] for x in tr], index=[x[0].year for x in tr]).groupby(level=0).sum() if tr else pd.Series(dtype=float)
            row["yrs_pos"] = f"{int((yr > 0).sum())}/{len(yr)}"
            rows.append(row)
        print(f"done {fam} {name}", flush=True)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 3000)
    sw = df[df.fam == "SW2"].copy()
    knobs = sw["var"].str.split(" ", expand=True)
    knobs.columns = ["side", "trend", "depth", "days", "buf", "exit"]
    sw = pd.concat([sw, knobs], axis=1)
    for grp, syms in (("INDICES (6)", IDX), ("US500+US100+DAX", IDX[:2] + ("DEUIDXEUR",)), ("GOLD", ("XAUUSD",))):
        g = sw[sw.sym.isin(syms)]
        if g.empty:
            continue
        # pool per variant: trade-weighted mean across the group's markets
        def pool(x):
            n = x.n.sum()
            out = {"n": n, "m": (x.m * x.n).sum() / n if n else np.nan}
            for nm, _, _ in P:
                nn = x["n_" + nm].sum()
                out[nm] = (x[nm].fillna(0) * x["n_" + nm]).sum() / nn if nn else np.nan
            return pd.Series(out)
        pv = g.groupby(["var", "side", "trend", "depth", "days", "buf", "exit"]).apply(pool).reset_index()
        print(f"\n## SW2 {grp}: {len(pv)} variants")
        for side in ("L", "S"):
            q = pv[pv.side == side]
            print(f"  side {side}: share of variants > 0: all {100 * (q.m > 0).mean():.0f}%, "
                  f"19-21 {100 * (q.p19_21 > 0).mean():.0f}%, 22-23 {100 * (q.p22_23 > 0).mean():.0f}%, "
                  f"24-26 {100 * (q.p24_26 > 0).mean():.0f}%; median {q.m.median():+.3f}")
            for k in ("trend", "depth", "days", "buf", "exit"):
                t = q.groupby(k)[["m", "p19_21", "p22_23", "p24_26"]].median().round(3)
                t["pos"] = q.groupby(k).m.apply(lambda x: f"{100 * (x > 0).mean():.0f}%")
                t["n_med"] = q.groupby(k).n.median()
                print(f"   by {k}:\n" + "\n".join("     " + l for l in t.to_string().splitlines()))
            top = q[(q.p19_21 > 0) & (q.p22_23 > 0)].sort_values("m", ascending=False).head(12)
            print("   top (positive in 19-21 and 22-23; 24-26 shown as the check):")
            print("\n".join("     " + l for l in top.round(3).to_string(index=False).splitlines()))
    base = "L none d1 D2 b0.1 fri"
    print(f"\n## Base variant {base} per market and year (R sum)")
    for s in bars:
        tr = keep.get(("SW2", base, s), [])
        if tr:
            yr = pd.Series([x[1] for x in tr], index=[x[0].year for x in tr]).groupby(level=0).agg(["count", "sum"])
            print(f"  {s:14s} " + " ".join(f"{y}:{int(r['count'])}/{r['sum']:+.1f}" for y, r in yr.iterrows()))
    print("\n## WBOL2 (gold weekly breakout with trend filters)")
    print(df[(df.fam == "WBOL2")][["var", "sym", "n", "m", "p19_21", "p22_23", "p24_26", "yrs_pos"]]
          .query("sym == 'XAUUSD' or sym == 'XAGUSD' or sym in @IDX").round(3).to_string(index=False))
    for fam, name, s in [f.split("|") for f in os.environ.get("PRINT_TRADES", "").split(";") if f]:
        for t, r, _, sd in keep.get((fam, name, s), []):
            print(f"TRADE,{fam},{name},{s},{t.isoformat()},{sd},{r:.4f}")


def main():
    bars = {}
    import glob
    syms = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in glob.glob("m5/**/*.csv.gz", recursive=True)})
    for s in syms:
        df = widen.load(s)
        if df is not None:
            bars[s] = H(df)
            print(f"{s}: {bars[s].n} H1 bars, {bars[s].nd} days, {bars[s].t[0]} to {bars[s].t[-1]}", flush=True)
    V = variants()
    if os.environ.get("ROUND") == "12":
        return main12(bars, V)
    res = {}
    rows = []
    for fam, name, fn in V:
        for s, b in bars.items():
            tr = fn(b, s)
            res[(fam, name, s)] = tr
            a = per(tr, None, TRAIN_END)
            v = per(tr, TRAIN_END, RECENT)
            z = per(tr, RECENT, None)
            rows.append((fam, name, s, *a, *v, *z))
        print(f"done {fam} {name}", flush=True)
    df = pd.DataFrame(rows, columns=["fam", "var", "sym", "n_tr", "r_tr", "n_va", "r_va", "n_te", "r_te"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 2000)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/bigmove_grid.csv", index=False)

    print("\n## 1. Every variant pooled over all 8 markets (same rules everywhere)")
    pooled = []
    for (fam, name), g in df.groupby(["fam", "var"], sort=False):
        tr = [x for s in bars for x in res[(fam, name, s)]]
        pooled.append((fam, name, *per(tr, None, TRAIN_END), *per(tr, TRAIN_END, RECENT), *per(tr, RECENT, None)))
    P = pd.DataFrame(pooled, columns=["fam", "var", "n_tr", "r_tr", "n_va", "r_va", "n_te", "r_te"])
    P["score"] = P[["r_tr", "r_va"]].min(axis=1)
    print(P.sort_values("score", ascending=False).round(3).to_string(index=False))

    print("\n## 2. Per family: best pooled variant by TRAIN+VAL (min of the two), then its TEST")
    for fam, g in P.groupby("fam"):
        top = g.sort_values("score", ascending=False).iloc[0]
        print(f"  {fam:4s} {top['var']:22s} train {top.r_tr:+.3f} ({top.n_tr}) val {top.r_va:+.3f} ({top.n_va}) "
              f"TEST {top.r_te:+.3f} ({top.n_te})")

    print("\n## 3. Per market: (family, market) best variant on TRAIN+VAL; kept if both > +0.05R and n_tr >= 30")
    keep = []
    for (fam, s), g in df.groupby(["fam", "sym"]):
        g = g[(g.n_tr >= 30) & (g.n_va >= 15)].copy()
        if g.empty:
            continue
        g["score"] = g[["r_tr", "r_va"]].min(axis=1)
        top = g.sort_values("score", ascending=False).iloc[0]
        flag = top.score > 0.05
        print(f"  {'KEEP' if flag else '    '} {fam:4s} {s} {top['var']:22s} train {top.r_tr:+.3f} ({top.n_tr}) "
              f"val {top.r_va:+.3f} ({top.n_va}) TEST {top.r_te:+.3f} ({top.n_te})")
        if flag:
            keep.append((fam, top["var"], s))
    port = [x for k in keep for x in res[k]]
    report_portfolio("Selected portfolio, TEST period only (Dec 2023 - Dec 2026)", port, RECENT)
    report_portfolio("Selected portfolio, all years (in-sample before Dec 2023)", port)

    print("\n## 4. Walk-forward: each year, each (family, market) uses the variant best on all earlier years "
          "(needs mean > +0.05R on >= 30 earlier trades)")
    wf, wfam = [], []
    for Y in range(2019, 2027):
        cut = pd.Timestamp(f"{Y}-01-01", tz=C.TZ)
        nxt = pd.Timestamp(f"{Y + 1}-01-01", tz=C.TZ)
        chosen = 0
        for fam in sorted(set(f for f, _, _ in V)):
            for s in bars:
                best, bk = 0.05, None
                for (f, name, ss), tr in res.items():
                    if f != fam or ss != s:
                        continue
                    n, m = per(tr, None, cut)
                    if n >= 30 and m > best:
                        best, bk = m, (f, name, ss)
                if bk:
                    chosen += 1
                    got = [x for x in res[bk] if cut <= x[0] < nxt]
                    wf += got
                    wfam += [(x[0], x[1], fam, s, bk[1]) for x in got]
        print(f"  {Y}: {chosen} (family, market) slots active")
    report_portfolio("Walk-forward portfolio 2019-2026 (every trade chosen without seeing its year)", wf)
    report_portfolio("Walk-forward portfolio, Dec 2023 - Dec 2026", wf, RECENT)

    print("\n## 5. Walk-forward by family")
    wfdf = pd.DataFrame(wfam, columns=["t", "r", "fam", "sym", "var"])
    wfdf["test"] = wfdf.t >= RECENT
    print(wfdf.groupby(["fam", "test"]).r.agg(["count", "mean", "sum"]).round(3).to_string())
    print(wfdf.groupby(["fam", "sym"]).r.agg(["count", "mean", "sum"]).round(3).to_string())
    print("\n## 7. Robustness: share of variants with mean > 0, by family and market (ALL = all years, R22 = 2022 onward)")
    R22 = pd.Timestamp("2022-01-01", tz=C.TZ)
    rob = []
    for (fam, name, s), tr in res.items():
        n1, m1 = per(tr)
        n2, m2 = per(tr, R22)
        rob.append((fam, s, n1, m1, n2, m2))
    rb = pd.DataFrame(rob, columns=["fam", "sym", "n", "m", "n22", "m22"])
    tab = rb.groupby(["sym", "fam"]).agg(vars=("m", "size"), pos_all=("m", lambda x: (x > 0).mean()),
                                         med_all=("m", "median"), pos_r22=("m22", lambda x: (x > 0).mean()),
                                         med_r22=("m22", "median"), n_per_yr=("n", "median"))
    print(tab.round(3).to_string())

    print("\n## 8. Best variant per (family, market) on 2022 onward only (IN-SAMPLE, for ideas only)")
    for (fam, s), g in rb.assign(var=[k[1] for k in res]).groupby(["fam", "sym"]):
        g = g[g.n22 >= 30]
        if g.empty:
            continue
        top = g.sort_values("m22", ascending=False).iloc[0]
        if top.m22 > 0.15:
            print(f"  {fam:5s} {s:14s} {top['var']:22s} 2022+ {top.m22:+.3f} ({top.n22}) all {top.m:+.3f} ({top.n})")

    focus = [f.split("|") for f in os.environ.get("FOCUS", "").split(";") if f]
    for fam, name, s in focus:
        tr = res.get((fam, name, s))
        if not tr:
            continue
        d = pd.DataFrame([(t, r, sd) for t, r, _, sd in tr], columns=["t", "r", "side"])
        d["year"] = d.t.dt.year
        print(f"\n## FOCUS {fam} {name} {s}: {len(d)} trades, avg {d.r.mean():+.3f}R")
        print(d.pivot_table(index="year", columns="side", values="r", aggfunc=["count", "mean", "sum"]).round(2).to_string())

    for fam, name, s in [f.split("|") for f in os.environ.get("PRINT_TRADES", "").split(";") if f]:
        for t, r, _, sd in res.get((fam, name, s), []):
            print(f"TRADE,{fam},{name},{s},{t.isoformat()},{sd},{r:.4f}")

    print("\n## 6. Last-year picks (what walk-forward would trade in 2026)")
    print(wfdf[wfdf.t.dt.year == 2026].groupby(["fam", "sym", "var"]).r.agg(["count", "mean", "sum"]).round(3).to_string())


def fetch_h1(sym, y0, y1=2100):
    """Dukascopy monthly 1-hour candle files (12 requests a year instead of ~260 daily M1 files)."""
    import lzma
    import time
    import urllib.error
    import urllib.request
    from . import dukascopy
    dt = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
    p = dukascopy.POINT.get(sym) or {"USDJPY": 1e3, "AUDUSD": 1e5, "USDCAD": 1e5, "EURJPY": 1e3, "GBPJPY": 1e3}[sym]
    os.makedirs("m5", exist_ok=True)
    now = pd.Timestamp.utcnow()
    for y in range(y0, min(y1, now.year) + 1):
        parts = []
        for m in range(1, 13):
            if (y, m) >= (now.year, now.month):
                break
            url = f"https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m - 1:02d}/BID_candles_hour_1.bi5"
            raw = None
            for a in range(12):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                        raw = r.read()
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        raw = b""
                        break
                    time.sleep(2 + 3 * a)
                except Exception:
                    time.sleep(2 + 3 * a)
            if not raw:
                print(f"missing {sym} {y}-{m:02d}", flush=True)
                continue
            d = lzma.decompress(raw)
            n = len(d) // 24
            r = np.frombuffer(d[: n * 24], dtype=dt)
            col = lambda k: r[k].astype(r[k].dtype.newbyteorder("=")).astype("float64")
            idx = pd.Timestamp(y, m, 1, tz="UTC") + pd.to_timedelta(col("t").astype("int64"), unit="s")
            df = pd.DataFrame({"open": col("o") / p, "high": col("h") / p, "low": col("l") / p, "close": col("c") / p,
                               "v": col("v")}, index=idx)
            parts.append(df[df.v > 0].drop(columns="v"))
            time.sleep(0.5)
        if parts:
            df = pd.concat(parts).sort_index()
            df.index = df.index.tz_convert(C.TZ)
            df.to_csv(f"m5/{sym}_{y}.csv.gz")
            print(f"{sym} {y}: {len(df)} H1 bars", flush=True)


if __name__ == "__main__":
    if os.environ.get("MODE") == "fetch_h1":
        fetch_h1(os.environ["SYMBOL"], int(os.environ.get("Y0", "2016")), int(os.environ.get("Y1", "2100")))
    else:
        main()
