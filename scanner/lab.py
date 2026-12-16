"""Strategy lab: many strategy families, one honest test.

Every strategy produces trades with a fixed stop (1R) and a target or time exit. Results are in R
after spread. Variants are ranked on TRAIN months only, then judged on TEST months.

Families
  lbo   London breakout of the Asia range
  orb   New York opening-range breakout
  fade  Asia/London range sweep-and-reverse (ICT Judas / turtle soup)
  fvg   ICT FVG continuation in the trend direction, inside killzones
  ob    ICT order-block retest in the trend direction
  don   daily Donchian breakout trend following
  ma    daily moving-average trend with ATR stop
  rsi   RSI(2) pullback mean reversion with 200-day trend filter (daily)
  bb    Bollinger-band fade on H1 during the Asia session
Filters that can be added to the intraday ones: daily trend (close vs 20/50-day MA), killzone, weekday.
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from . import config as C

SPLIT = pd.Timestamp(os.environ.get("SPLIT", "2026-07-01"), tz=C.TZ)
SPREAD = {"EURUSD": 0.00008, "GBPUSD": 0.00012, "XAUUSD": 0.30}
MIN_RISK = {"EURUSD": 0.0003, "GBPUSD": 0.0004, "XAUUSD": 1.0}   # skip trades with stops tighter than this
ROLL = pd.Timedelta(hours=7)


# ------------------------------------------------------------------ data helpers

class Bars:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.idx = df.index
        self.o = df.open.to_numpy()
        self.h = df.high.to_numpy()
        self.l = df.low.to_numpy()
        self.c = df.close.to_numpy()
        self.minute = (df.index.hour * 60 + df.index.minute).to_numpy()
        self.tdate = (df.index + ROLL).tz_localize(None).normalize()
        self.dow = self.tdate.dayofweek.to_numpy()


def daily_from(df):
    d = df.groupby((df.index + ROLL).tz_localize(None).normalize()).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return d[d.index.dayofweek < 5]


def atr(d, n=14):
    pc = d.close.shift(1)
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def rsi(x, n):
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


# ------------------------------------------------------------------ simulators

def run_trade(b: Bars, i, side, entry, stop, target, last_i, sym):
    """Market or already-filled trade from bar i (inclusive). Stop first if both hit in one bar."""
    risk = abs(entry - stop)
    if risk < MIN_RISK[sym]:
        return None
    for m in range(i, min(last_i, len(b.c) - 1) + 1):
        if side > 0:
            if b.l[m] <= stop:
                return -1 - SPREAD[sym] / risk
            if target is not None and b.h[m] >= target:
                return (target - entry) / risk - SPREAD[sym] / risk
        else:
            if b.h[m] >= stop:
                return -1 - SPREAD[sym] / risk
            if target is not None and b.l[m] <= target:
                return (entry - target) / risk - SPREAD[sym] / risk
    m = min(last_i, len(b.c) - 1)
    return side * (b.c[m] - entry) / risk - SPREAD[sym] / risk


def limit_trade(b: Bars, i, side, entry, stop, target, expiry_i, last_i, sym):
    """Limit order placed at bar i; fills when touched before expiry."""
    for m in range(i, min(expiry_i, len(b.c) - 1) + 1):
        if (side > 0 and b.l[m] <= entry) or (side < 0 and b.h[m] >= entry):
            # same bar: assume stop checked from next bar if the fill bar didn't reach it
            if abs(entry - stop) < MIN_RISK[sym]:
                return None
            if (side > 0 and b.l[m] <= stop) or (side < 0 and b.h[m] >= stop):
                return -1 - SPREAD[sym] / abs(entry - stop)
            return run_trade(b, m + 1, side, entry, stop, target, last_i, sym) if m + 1 < len(b.c) else None
    return None


def end_of_day_index(b: Bars, i, minute_cut):
    """Index of the last bar on the same trading date at or before minute_cut (NY), else last bar of the date."""
    td = b.tdate[i]
    j = i
    n = len(b.c)
    while j + 1 < n and b.tdate[j + 1] == td and (b.minute[j + 1] <= minute_cut or b.minute[j + 1] >= 17 * 60):
        j += 1
    return j


# ------------------------------------------------------------------ context per day

class DayCtx:
    def __init__(self, b: Bars):
        d = daily_from(b.df)
        self.d = d
        self.ma20 = d.close.rolling(20).mean().shift(1)
        self.ma50 = d.close.rolling(50).mean().shift(1)
        self.prev_close = d.close.shift(1)
        self.atr = atr(d).shift(1)

    def trend(self, td, kind):
        if kind == "none":
            return 0
        ma = self.ma20 if kind == "ma20" else self.ma50
        if td not in ma.index or np.isnan(ma[td]):
            return None
        return 1 if self.prev_close[td] > ma[td] else -1


def session_range(b: Bars, start_min, end_min):
    """Per trading date: (high, low, last index) of bars with start<=minute<end (handles midnight wrap)."""
    out = {}
    if start_min < end_min:
        mask = (b.minute >= start_min) & (b.minute < end_min)
    else:
        mask = (b.minute >= start_min) | (b.minute < end_min)
    idxs = np.nonzero(mask)[0]
    if not len(idxs):
        return out
    tds = b.tdate[idxs]
    df = pd.DataFrame({"h": b.h[idxs], "l": b.l[idxs], "i": idxs}, index=tds)
    g = df.groupby(level=0)
    for td, hh, ll, ii, cnt in zip(g.h.max().index, g.h.max().values, g.l.min().values, g.i.max().values, g.size().values):
        if cnt >= (end_min - start_min) % 1440 // 5 * 0.7:
            out[td] = (hh, ll, ii)
    return out


# ------------------------------------------------------------------ strategy families (yield R per trade with timestamp)

def s_breakout(b, dc, sym, rng, window, tgt, stop_kind, exit_min, trend):
    """Range breakout: range = rng (start,end) minutes; trade the first close beyond it within window."""
    ranges = session_range(b, *rng)
    out = []
    for td, (hh, ll, last) in ranges.items():
        width = hh - ll
        if width <= 0:
            continue
        tr = dc.trend(td, trend)
        if tr is None:
            continue
        i = last + 1
        while i < len(b.c) and b.tdate[i] == td and b.minute[i] < window[1]:
            if b.minute[i] >= window[0]:
                side = 1 if b.c[i] > hh else -1 if b.c[i] < ll else 0
                if side and (tr == 0 or side == tr):
                    if i + 1 >= len(b.c):
                        break
                    entry = b.o[i + 1]
                    stop = (ll if side > 0 else hh) if stop_kind == "far" else (hh + ll) / 2
                    if (entry - stop) * side <= 0:
                        break
                    target = entry + side * tgt * abs(entry - stop) if tgt else None
                    r = run_trade(b, i + 1, side, entry, stop, target, end_of_day_index(b, i, exit_min), sym)
                    if r is not None:
                        out.append((b.idx[i], r))
                    break
            i += 1
    return out


def s_fade(b, dc, sym, rng, window, tgt, exit_min, trend):
    """Range sweep and reverse: wick beyond the range, close back inside -> fade toward the other side."""
    ranges = session_range(b, *rng)
    out = []
    for td, (hh, ll, last) in ranges.items():
        tr = dc.trend(td, trend)
        if tr is None or hh <= ll:
            continue
        i = last + 1
        ext_h, ext_l = -np.inf, np.inf
        while i < len(b.c) and b.tdate[i] == td and b.minute[i] < window[1]:
            ext_h, ext_l = max(ext_h, b.h[i]), min(ext_l, b.l[i])
            if b.minute[i] >= window[0]:
                side = 0
                if ext_h > hh and b.c[i] < hh:
                    side, stop = -1, ext_h
                elif ext_l < ll and b.c[i] > ll:
                    side, stop = 1, ext_l
                if side and (tr == 0 or side == tr) and i + 1 < len(b.c):
                    entry = b.o[i + 1]
                    if (entry - stop) * side <= 0:
                        break
                    target = (ll if side < 0 else hh) if tgt == "range" else entry + side * tgt * abs(entry - stop)
                    if (target - entry) * side <= 0:
                        break
                    r = run_trade(b, i + 1, side, entry, stop, target, end_of_day_index(b, i, exit_min), sym)
                    if r is not None:
                        out.append((b.idx[i], r))
                    break
            i += 1
    return out


def s_fvg(b, dc, sym, window, tgt, entry_kind, trend, disp, exit_min, use_ob=False):
    """Trend-direction FVG (or order block) retrace inside a time window. One trade per day."""
    out = []
    body = np.abs(b.c - b.o)
    avg = pd.Series(body).rolling(20).mean().shift(1).to_numpy()
    done_day = None
    for i in range(3, len(b.c) - 1):
        if not (window[0] <= b.minute[i] < window[1]) or b.dow[i] >= 5:
            continue
        td = b.tdate[i]
        if td == done_day:
            continue
        tr = dc.trend(td, trend)
        if not tr:
            continue
        c1, c2 = i - 2, i - 1
        if tr > 0 and b.l[i] > b.h[c1]:
            lo, hi = b.h[c1], b.l[i]
        elif tr < 0 and b.h[i] < b.l[c1]:
            lo, hi = b.h[i], b.l[c1]
        else:
            continue
        if disp and not (avg[c2] > 0 and body[c2] >= disp * avg[c2] and np.sign(b.c[c2] - b.o[c2]) == tr):
            continue
        if use_ob:
            # order block: last opposite candle before the displacement candle
            k = c1
            while k > i - 6 and np.sign(b.c[k] - b.o[k]) == tr:
                k -= 1
            if np.sign(b.c[k] - b.o[k]) == tr:
                continue
            lo, hi = b.l[k], b.h[k]
            stop = lo if tr > 0 else hi
            entry = hi if tr > 0 else lo
        else:
            entry = {"near": hi if tr > 0 else lo, "ce": (lo + hi) / 2}[entry_kind]
            stop = b.l[c1] if tr > 0 else b.h[c1]
        if (entry - stop) * tr <= 0:
            continue
        target = entry + tr * tgt * abs(entry - stop)
        r = limit_trade(b, i + 1, tr, entry, stop, target, i + 12, end_of_day_index(b, i, exit_min), sym)
        done_day = td
        if r is not None:
            out.append((b.idx[i], r))
    return out


def s_daily(d, sym, kind, p1, p2, stop_atr, tgt):
    """Daily trend/mean-reversion strategies simulated on daily bars (stop first)."""
    out = []
    a = atr(d).to_numpy()
    c, h, l, o = d.close.to_numpy(), d.high.to_numpy(), d.low.to_numpy(), d.open.to_numpy()
    idx = d.index
    if kind == "don":
        hi = d.high.rolling(p1).max().shift(1).to_numpy()
        lo = d.low.rolling(p1).min().shift(1).to_numpy()
        ex_hi = d.high.rolling(p2).max().shift(1).to_numpy()
        ex_lo = d.low.rolling(p2).min().shift(1).to_numpy()
    elif kind == "ma":
        f = d.close.rolling(p1).mean().to_numpy()
        s = d.close.rolling(p2).mean().to_numpy()
    elif kind == "rsi":
        r = rsi(d.close, 2).to_numpy()
        ma = d.close.rolling(200 if len(d) > 230 else 100).mean().to_numpy()
    i = 1
    n = len(c)
    while i < n - 1:
        side = 0
        if np.isnan(a[i]):
            i += 1
            continue
        if kind == "don" and not np.isnan(hi[i]):
            side = 1 if c[i] > hi[i] else -1 if c[i] < lo[i] else 0
        elif kind == "ma" and not np.isnan(s[i]) and not np.isnan(s[i - 1]):
            side = 1 if (f[i] > s[i] and f[i - 1] <= s[i - 1]) else -1 if (f[i] < s[i] and f[i - 1] >= s[i - 1]) else 0
        elif kind == "rsi" and not np.isnan(ma[i]):
            side = 1 if (r[i] < p1 and c[i] > ma[i]) else -1 if (r[i] > 100 - p1 and c[i] < ma[i]) else 0
        if not side:
            i += 1
            continue
        entry = o[i + 1]
        stop = entry - side * stop_atr * a[i]
        risk = abs(entry - stop)
        target = entry + side * tgt * risk if tgt else None
        res = None
        for m in range(i + 1, n):
            if (side > 0 and l[m] <= stop) or (side < 0 and h[m] >= stop):
                res = -1
                break
            if target is not None and ((side > 0 and h[m] >= target) or (side < 0 and l[m] <= target)):
                res = tgt
                break
            # exits by signal
            if kind == "don" and ((side > 0 and c[m] < ex_lo[m]) or (side < 0 and c[m] > ex_hi[m])):
                res = side * (c[m] - entry) / risk
                break
            if kind == "ma" and ((side > 0 and f[m] < s[m]) or (side < 0 and f[m] > s[m])):
                res = side * (c[m] - entry) / risk
                break
            if kind == "rsi" and (m - i >= p2 or (side > 0 and r[m] > 70) or (side < 0 and r[m] < 30)):
                res = side * (c[m] - entry) / risk
                break
        if res is None:
            break
        out.append((idx[i].tz_localize(C.TZ), res - SPREAD[sym] / risk))
        i = m + 1
    return out


def s_bb(b, sym, n, k, tgt_mid, session):
    """H1 Bollinger fade during a session window, target the mean or 1R, stop 1 band-width beyond."""
    h1 = b.df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    mid = h1.close.rolling(n).mean()
    sd = h1.close.rolling(n).std()
    up, dn = mid + k * sd, mid - k * sd
    hb = Bars(h1)
    out = []
    i = n
    while i < len(h1) - 2:
        mnt = hb.minute[i]
        if not (session[0] <= mnt < session[1] if session[0] < session[1] else (mnt >= session[0] or mnt < session[1])):
            i += 1
            continue
        side = -1 if hb.c[i] > up.iloc[i] else 1 if hb.c[i] < dn.iloc[i] else 0
        if not side:
            i += 1
            continue
        entry = hb.o[i + 1]
        stop = entry - side * k * sd.iloc[i]
        target = mid.iloc[i] if tgt_mid else entry + side * abs(entry - stop)
        if (target - entry) * side <= 0:
            i += 1
            continue
        r = run_trade(hb, i + 1, side, entry, stop, target, i + 12, sym)
        if r is not None:
            out.append((hb.idx[i], r))
        i += 6
    return out


# ------------------------------------------------------------------ grid

M = lambda hhmm: int(hhmm[:2]) * 60 + int(hhmm[3:])


def variants():
    for rng, win in (((M("20:00"), M("00:00")), (M("02:00"), M("05:00"))),
                     ((M("00:00"), M("02:00")), (M("02:00"), M("05:00"))),
                     ((M("02:00"), M("05:00")), (M("07:00"), M("10:00")))):
        for tgt, sk, ex, tr in itertools.product((1.0, 1.5, 2.0, None), ("far", "mid"), (M("11:00"), M("16:00")), ("none", "ma20", "ma50")):
            yield ("lbo", dict(rng=rng, window=win, tgt=tgt, stop_kind=sk, exit_min=ex, trend=tr))
            yield ("fade", dict(rng=rng, window=win, tgt=tgt or "range", exit_min=ex, trend=tr))
    for rng in ((M("08:00"), M("08:30")), (M("09:30"), M("10:00")), (M("07:00"), M("08:00"))):
        win = (rng[1], M("11:00"))
        for tgt, sk, tr in itertools.product((1.0, 1.5, 2.0, None), ("far", "mid"), ("none", "ma20", "ma50")):
            yield ("orb", dict(rng=rng, window=win, tgt=tgt, stop_kind=sk, exit_min=M("15:00"), trend=tr))
    for win in ((M("02:00"), M("05:00")), (M("07:00"), M("11:00")), (M("03:00"), M("04:00")), (M("10:00"), M("11:00"))):
        for tgt, en, tr, disp in itertools.product((1.0, 2.0, 3.0), ("near", "ce"), ("ma20", "ma50"), (0, 1.5)):
            yield ("fvg", dict(window=win, tgt=tgt, entry_kind=en, trend=tr, disp=disp, exit_min=M("16:00")))
        for tgt, tr in itertools.product((1.0, 2.0, 3.0), ("ma20", "ma50")):
            yield ("ob", dict(window=win, tgt=tgt, entry_kind="near", trend=tr, disp=1.5, exit_min=M("16:00"), use_ob=True))
    for p1, p2 in ((20, 10), (55, 20), (10, 5)):
        for st, tg in itertools.product((2.0, 3.0), (None, 3.0)):
            yield ("don", dict(kind="don", p1=p1, p2=p2, stop_atr=st, tgt=tg))
    for p1, p2 in ((10, 30), (20, 50), (50, 100)):
        for st, tg in itertools.product((2.0, 3.0), (None, 3.0)):
            yield ("ma", dict(kind="ma", p1=p1, p2=p2, stop_atr=st, tgt=tg))
    for p1, p2 in ((5, 5), (10, 5), (10, 10)):
        for st in (1.5, 3.0):
            yield ("rsi", dict(kind="rsi", p1=p1, p2=p2, stop_atr=st, tgt=None))
    for n, k, tm, ses in itertools.product((20,), (2.0, 2.5), (True, False), ((M("19:00"), M("01:00")), (M("12:00"), M("17:00")))):
        yield ("bb", dict(n=n, k=k, tgt_mid=tm, session=ses))


def run_variant(fam, prm, b, dc, sym):
    if fam in ("lbo", "orb"):
        return s_breakout(b, dc, sym, **prm)
    if fam == "fade":
        return s_fade(b, dc, sym, **prm)
    if fam in ("fvg", "ob"):
        return s_fvg(b, dc, sym, **prm)
    if fam in ("don", "ma", "rsi"):
        return s_daily(dc.d, sym, **prm)
    if fam == "bb":
        return s_bb(b, sym, **prm)
    raise ValueError(fam)


def label(fam, prm):
    def f(v):
        if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, (int, np.integer)) for x in v):
            return f"{v[0] // 60:02d}{v[0] % 60:02d}-{v[1] // 60:02d}{v[1] % 60:02d}"
        if isinstance(v, (int, np.integer)) and v > 300:
            return f"{v // 60:02d}{v % 60:02d}"
        return str(v)
    return fam + " " + " ".join(f"{k}={f(v)}" for k, v in prm.items() if not (k == "kind" and fam in ("don", "ma", "rsi", "tsmom", "ibs", "nr")))


def stats(rs):
    if not rs:
        return dict(n=0, r=np.nan, tot=0.0, pf=np.nan, dd=0.0)
    r = np.array(rs)
    eq = np.cumsum(r)
    dd = float((np.maximum.accumulate(eq) - eq).max()) if len(eq) else 0.0
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(r), r=float(r.mean()), tot=float(r.sum()), pf=float(pos / neg) if neg > 0 else np.inf, dd=dd)


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "400"))
    frames = {s: dukascopy.history(s, days) for s in C.SYMBOLS}
    bars = {s: Bars(df) for s, df in frames.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    rows = []
    t0 = time.time()
    vs = list(variants())
    print(f"{len(vs)} variants x {len(bars)} markets", flush=True)
    for k, (fam, prm) in enumerate(vs):
        name = label(fam, prm)
        for sym in bars:
            trades = run_variant(fam, prm, bars[sym], dcs[sym], sym)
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
    res.to_csv("results/lab.csv", index=False)
    report(res)


def report(res):
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_colwidth", 90)
    cols = ["variant", "symbol", "n_train", "r_train", "pf_train", "n_test", "r_test", "pf_test", "tot_test", "dd_test"]
    print(f"\nTRAIN before {SPLIT:%Y-%m-%d}, TEST after. R per trade after spread. {len(res)} variant-market rows.\n")
    ok = res[(res.n_train >= 25)]
    print("## Per family: best train variant per market, and its test result")
    best = ok.sort_values("r_train", ascending=False).groupby(["family", "symbol"]).head(1)
    print(best[cols + ["family"]].sort_values(["family", "symbol"]).round(3).to_string(index=False))
    print("\n## Top 40 variant-market rows by TRAIN R/trade (n_train >= 25)")
    print(ok.sort_values("r_train", ascending=False).head(40)[cols].round(3).to_string(index=False))
    print("\n## Survivors: positive in train AND test, n_train>=25, n_test>=15, PF test >= 1.2")
    surv = ok[(ok.r_train > 0) & (ok.r_test > 0) & (ok.n_test >= 15) & (ok.pf_test >= 1.2)]
    print(f"{len(surv)} of {len(ok)} rows")
    print(surv.sort_values("tot_test", ascending=False).head(60)[cols].round(3).to_string(index=False))
    print("\n## Variants that survive on 2+ markets")
    g = surv.groupby("variant").symbol.nunique()
    multi = g[g >= 2].index
    print(surv[surv.variant.isin(multi)].sort_values(["variant", "symbol"])[cols].round(3).to_string(index=False))
    # how often would a random variant pass? (sanity on luck)
    frac = len(surv) / max(len(ok), 1)
    print(f"\nShare of rows passing: {frac:.1%}. If the strategies had no edge, roughly a quarter to a third "
          "of rows would still be positive in both halves by luck, so only survivors with large n, high PF "
          "and several markets mean much.")


if __name__ == "__main__":
    main()
