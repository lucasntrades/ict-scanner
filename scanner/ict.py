"""ICT market maker model setup detection (playbook v1).

Input: M5 bars indexed by bar-open time in New York time, columns open/high/low/close.
Every check for a setup uses only bars that had closed by the time the setup is confirmed,
so the same code runs live and in replay without look-ahead.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import time, timedelta

import numpy as np
import pandas as pd

from . import config as C

ROLL = pd.Timedelta(hours=7)  # 17:00 New York rollover -> next trading date
M5 = pd.Timedelta(minutes=5)


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def in_window(ts: pd.Timestamp, start: str, end: str) -> bool:
    a, b, x = _t(start), _t(end), ts.time()
    return a <= x < b if a < b else (x >= a or x < b)


def killzone_of(ts: pd.Timestamp) -> str | None:
    for name, (a, b) in C.KILLZONES.items():
        if in_window(ts, a, b):
            return name
    return None


def trading_date(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return (idx + ROLL).tz_localize(None).normalize()


# ---------------------------------------------------------------- resampling

def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(trading_date(df.index))
    d = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    d = d[d.index.day_of_week < 5]  # Sunday-evening bars already roll into Monday
    return d


def resample_h4(df: pd.DataFrame) -> pd.DataFrame:
    shifted = df.copy()
    shifted.index = df.index + ROLL  # 4H candles opening 17,21,01,05,09,13 NY
    h4 = shifted.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h4.index = h4.index - ROLL
    return h4


def resample_m15(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


# ---------------------------------------------------------------- primitives

def fractal_swings(df: pd.DataFrame):
    """3-bar fractals. Returns arrays of (index_pos, price) for highs and lows."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    hi = [i for i in range(1, len(df) - 1) if h[i] > h[i - 1] and h[i] > h[i + 1]]
    lo = [i for i in range(1, len(df) - 1) if l[i] < l[i - 1] and l[i] < l[i + 1]]
    return hi, lo


def fvgs(df: pd.DataFrame, bar: pd.Timedelta):
    """All FVGs. Each: dict(dir, lo, hi, c1, avail) where avail = close time of candle 3."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    out = []
    for i in range(2, len(df)):
        if l[i] > h[i - 2]:
            out.append(dict(dir="bull", lo=h[i - 2], hi=l[i], c1=i - 2, avail=df.index[i] + bar))
        elif h[i] < l[i - 2]:
            out.append(dict(dir="bear", lo=h[i], hi=l[i - 2], c1=i - 2, avail=df.index[i] + bar))
    return out


@dataclass
class Level:
    name: str
    price: float
    side: str          # "BSL" (above, highs) or "SSL" (below, lows)
    avail: pd.Timestamp
    htf: bool = False


@dataclass
class Setup:
    symbol: str
    direction: str            # "sell" (MMSM) or "buy" (MMBM)
    killzone: str
    sweep_time: pd.Timestamp
    swept: list
    sweep_extreme: float
    mss_time: pd.Timestamp
    confirmed_at: pd.Timestamp
    entry: float
    fvg: tuple
    stop: float
    t1: float | None
    t1_name: str | None
    t2: float | None
    t2_name: str | None
    rr: float | None
    ote: tuple
    draw: str | None
    draw_price: float | None
    premium_discount: str
    htf_array: str | None
    smt: bool | None
    silver_bullet: bool
    valid: bool
    reasons: list = field(default_factory=list)
    result: str | None = None
    result_r: float | None = None

    def key(self) -> str:
        return f"{self.symbol}|{self.direction}|{self.mss_time.isoformat()}"

    def as_dict(self):
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, pd.Timestamp):
                d[k] = v.isoformat()
        return d


# ---------------------------------------------------------------- context per trading day

class Context:
    """Precomputed levels and HTF arrays for one symbol."""

    def __init__(self, df5: pd.DataFrame, daily_ext: pd.DataFrame | None = None):
        self.df = df5
        self.h = df5["high"].to_numpy()
        self.l = df5["low"].to_numpy()
        self.o = df5["open"].to_numpy()
        self.c = df5["close"].to_numpy()
        self.idx = df5.index
        daily = resample_daily(df5)
        if daily_ext is not None and len(daily_ext):
            older = daily_ext[daily_ext.index < daily.index.min()]
            daily = pd.concat([older, daily])
        self.daily = daily
        self.h4 = resample_h4(df5)
        self.m15 = resample_m15(df5)
        self.body = np.abs(self.c - self.o)
        self.avg_body = pd.Series(self.body).rolling(20).mean().shift(1).to_numpy()
        self.m5_sw_hi, self.m5_sw_lo = fractal_swings(df5)

        # HTF FVGs (daily + 4H), with time they became known
        self.htf_fvgs = []
        for name, frame, bar in (("daily", daily, None), ("4H", self.h4, pd.Timedelta(hours=4))):
            if frame is None or len(frame) < 3:
                continue
            if name == "daily":
                f = frame.copy()
                # daily bar closes at 17:00 NY on its trading date
                f.index = pd.DatetimeIndex(f.index).tz_localize(C.TZ) + pd.Timedelta(hours=17)
                for g in fvgs(f, pd.Timedelta(0)):
                    g["tf"] = name
                    self.htf_fvgs.append(g)
            else:
                for g in fvgs(frame, bar):
                    g["tf"] = name
                    self.htf_fvgs.append(g)

        # M15 swing levels (known one bar after the swing bar closes)
        self.m15_levels: list[Level] = []
        hi, lo = fractal_swings(self.m15)
        for i in hi:
            self.m15_levels.append(Level("15m swing high", self.m15["high"].iloc[i], "BSL", self.m15.index[i + 1] + pd.Timedelta(minutes=15)))
        for i in lo:
            self.m15_levels.append(Level("15m swing low", self.m15["low"].iloc[i], "SSL", self.m15.index[i + 1] + pd.Timedelta(minutes=15)))

        self._day_cache: dict = {}

    def pos(self, ts: pd.Timestamp) -> int:
        return int(self.idx.searchsorted(ts))

    def taken(self, lv: Level, t: pd.Timestamp) -> bool:
        """Has price traded through the level between when it was known and t (exclusive)?"""
        a, b = self.pos(lv.avail), self.pos(t)
        if b <= a:
            return False
        if lv.side == "BSL":
            return self.h[a:b].max() > lv.price
        return self.l[a:b].min() < lv.price

    def day_levels(self, td: pd.Timestamp):
        """Session/day levels for trading date td (naive normalized)."""
        if td in self._day_cache:
            return self._day_cache[td]
        d = self.daily
        prev = d[d.index < td]
        day_start = (td - pd.Timedelta(hours=7)).tz_localize(C.TZ)  # 17:00 NY previous evening
        lv: list[Level] = []
        adr = None
        if len(prev):
            p = prev.iloc[-1]
            lv += [Level("previous day high", p.high, "BSL", day_start, True),
                   Level("previous day low", p.low, "SSL", day_start, True)]
            adr = float((prev["high"] - prev["low"]).tail(C.ADR_DAYS).mean())
            wk = prev.index.to_period("W-SUN")
            this_wk = pd.Timestamp(td).to_period("W-SUN")
            pw = prev[wk < this_wk]
            if len(pw):
                last_wk = pw.index.to_period("W-SUN")[-1]
                w = pw[pw.index.to_period("W-SUN") == last_wk]
                lv += [Level("previous week high", w.high.max(), "BSL", day_start, True),
                       Level("previous week low", w.low.min(), "SSL", day_start, True)]
            for n in (20, 40, 60):
                if len(prev) >= min(n, 10):
                    t = prev.tail(n)
                    lv += [Level(f"{n}-day IPDA high", t.high.max(), "BSL", day_start, True),
                           Level(f"{n}-day IPDA low", t.low.min(), "SSL", day_start, True)]
            # daily swing points still in play
            if len(prev) >= 3:
                hi, lo = fractal_swings(prev.tail(60))
                pt = prev.tail(60)
                for i in hi:
                    lv.append(Level("daily swing high", pt.high.iloc[i], "BSL", day_start, True))
                for i in lo:
                    lv.append(Level("daily swing low", pt.low.iloc[i], "SSL", day_start, True))
        # Asia range 20:00-00:00 and London 02:00-05:00
        mid = td.tz_localize(C.TZ)
        for name, a, b in (("Asia", mid - pd.Timedelta(hours=4), mid),
                           ("London", mid + pd.Timedelta(hours=2), mid + pd.Timedelta(hours=5))):
            s = self.df[(self.idx >= a) & (self.idx < b)]
            if len(s) >= 6:
                lv += [Level(f"{name} high", s.high.max(), "BSL", b), Level(f"{name} low", s.low.min(), "SSL", b)]
        self._day_cache[td] = (lv, adr)
        return lv, adr

    def live_levels(self, t: pd.Timestamp, side: str, lookback_days: int = 3):
        td = trading_date(pd.DatetimeIndex([t]))[0]
        lv, adr = self.day_levels(td)
        cutoff = t - pd.Timedelta(days=lookback_days)
        cands = [x for x in lv if x.side == side and x.avail <= t]
        cands += [x for x in self.m15_levels if x.side == side and cutoff <= x.avail <= t]
        return [x for x in cands if not self.taken(x, t)], adr

    def open_htf_fvgs(self, t: pd.Timestamp):
        out = []
        for g in self.htf_fvgs:
            if g["avail"] > t:
                continue
            a, b = self.pos(g["avail"]), self.pos(t)
            if b > a:
                # filled once price trades fully through the gap
                if g["dir"] == "bear" and self.h[a:b].max() >= g["hi"]:
                    continue
                if g["dir"] == "bull" and self.l[a:b].min() <= g["lo"]:
                    continue
            out.append(g)
        return out


# ---------------------------------------------------------------- bias

def bias_check(ctx: Context, t: pd.Timestamp, direction: str, extreme: float, price: float, swept=()):
    """Playbook step 1. Returns (ok, info dict, reasons)."""
    reasons = []
    sell = direction == "sell"
    lv_draw, adr = ctx.live_levels(t, "SSL" if sell else "BSL", lookback_days=0)
    lv_draw = [x for x in lv_draw if x.htf]
    info = dict(draw=None, draw_price=None, pd="?", htf=None)
    if not adr:
        return False, info, ["not enough daily history"]

    # 1. draw on liquidity: nearest untaken HTF old low (sell) / high (buy), or open daily FVG
    cands = [(x.price, x.name) for x in lv_draw if (x.price < price if sell else x.price > price)]
    for g in ctx.open_htf_fvgs(t):
        if g["tf"] != "daily":
            continue
        edge = g["hi"] if sell else g["lo"]
        if (edge < price) if sell else (edge > price):
            cands.append((edge, "open daily FVG"))
    if cands:
        p, n = (max(cands) if sell else min(cands))
        info.update(draw=n, draw_price=float(p))
        if abs(price - p) > C.DRAW_MAX_ADR * adr:
            reasons.append(f"draw ({n}) is more than {C.DRAW_MAX_ADR:g}x ADR away")
    else:
        reasons.append("no draw on liquidity in that direction")

    # 2. premium (sell) / discount (buy) of daily or 4H dealing range
    td = trading_date(pd.DatetimeIndex([t]))[0]
    prev = ctx.daily[ctx.daily.index < td].tail(20)
    h4 = ctx.h4[ctx.h4.index + pd.Timedelta(hours=4) <= t].tail(30)
    zones = []
    for fr in (prev, h4):
        if len(fr):
            mid = (fr.high.max() + fr.low.min()) / 2
            zones.append(price > mid)
    if sell:
        ok_pd = any(zones)
        info["pd"] = "premium" if ok_pd else "discount"
    else:
        ok_pd = any(not z for z in zones)
        info["pd"] = "discount" if ok_pd else "premium"
    if not ok_pd:
        reasons.append(f"price is not in {'premium' if sell else 'discount'}")

    # 3. sweep happened at a higher-timeframe PD array
    tol = C.HTF_NEAR_ADR * adr
    td_lv, _ = ctx.day_levels(td)
    side = "BSL" if sell else "SSL"
    near = next((x.name for x in swept if x.htf), None)
    for x in ([] if near else td_lv):
        if x.htf and x.side == side and abs(extreme - x.price) <= tol:
            near = x.name
            break
    if near is None:
        for g in ctx.open_htf_fvgs(t):
            if g["dir"] == ("bear" if sell else "bull") and g["lo"] - tol <= extreme <= g["hi"] + tol:
                near = f"{g['tf']} {'bearish' if sell else 'bullish'} FVG"
                break
    info["htf"] = near
    if near is None:
        reasons.append("sweep was not at a higher-timeframe PD array")
    return not reasons, info, reasons


# ---------------------------------------------------------------- SMT

def smt_divergence(df_a: pd.DataFrame, df_b: pd.DataFrame | None, t_sweep: pd.Timestamp, direction: str) -> bool | None:
    """True if A made a new 2-hour extreme at the sweep while B did not."""
    if df_b is None or not len(df_b):
        return None
    lb = pd.Timedelta(minutes=5 * C.SMT_LOOKBACK_BARS)
    win = pd.Timedelta(minutes=15)

    def made_new(df):
        before = df[(df.index >= t_sweep - lb) & (df.index < t_sweep - win)]
        at = df[(df.index >= t_sweep - win) & (df.index <= t_sweep + win)]
        if not len(before) or not len(at):
            return None
        return at.high.max() > before.high.max() if direction == "sell" else at.low.min() < before.low.min()

    a, b = made_new(df_a), made_new(df_b)
    if a is None or b is None:
        return None
    return bool(a and not b)


# ---------------------------------------------------------------- setup finder

def find_setups(symbol: str, df5: pd.DataFrame, daily_ext: pd.DataFrame | None = None,
                partner: pd.DataFrame | None = None, since: pd.Timestamp | None = None,
                ctx: Context | None = None) -> list[Setup]:
    ctx = ctx or Context(df5, daily_ext)
    cfg = C.SYMBOLS[symbol]
    n = len(df5)
    found: dict[str, Setup] = {}
    start = 0 if since is None else ctx.pos(since)
    for i in range(max(start, 25), n):
        ts = ctx.idx[i]
        kz = killzone_of(ts)
        if kz is None or ts.day_of_week >= 5:
            continue
        for direction in ("sell", "buy"):
            s = _try_setup(ctx, symbol, cfg, i, kz, direction, partner)
            if s and s.key() not in found:
                found[s.key()] = s
    return sorted(found.values(), key=lambda s: s.confirmed_at)


def _try_setup(ctx: Context, symbol, cfg, i, kz, direction, partner):
    sell = direction == "sell"
    h, l, c, o = ctx.h, ctx.l, ctx.c, ctx.o
    ts = ctx.idx[i]
    side = "BSL" if sell else "SSL"
    levels, adr = ctx.live_levels(ts, side)
    if not adr:
        return None
    swept = [x for x in levels if (h[i] > x.price if sell else l[i] < x.price)]
    if not swept:
        return None
    # close back inside within N bars (judge against the most extreme level swept)
    lvl = max(x.price for x in swept) if sell else min(x.price for x in swept)
    j_end = min(i + C.SWEEP_CLOSE_BACK_BARS, len(c))
    back = [j for j in range(i, j_end) if (c[j] < lvl if sell else c[j] > lvl)]
    if not back:
        return None

    # MSS reference: most recent confirmed M5 swing before the sweep bar
    ref_list = ctx.m5_sw_lo if sell else ctx.m5_sw_hi
    refs = [s for s in ref_list if s + 1 <= i - 1]
    if not refs:
        return None
    ref = refs[-1]
    ref_price = l[ref] if sell else h[ref]

    k = None
    for m in range(i + 1, min(i + 1 + C.MSS_MAX_BARS, len(c))):
        ext = h[i:m].max() if sell else l[i:m].min()
        if (c[m] > ext if sell else c[m] < ext):
            break
        if (c[m] < ref_price and c[m] < o[m]) if sell else (c[m] > ref_price and c[m] > o[m]):
            k = m
            break
    if k is None:
        return None
    # displacement in the leg
    disp = any(
        (c[m] < o[m] if sell else c[m] > o[m]) and ctx.avg_body[m] > 0 and ctx.body[m] >= C.DISPLACEMENT_MULT * ctx.avg_body[m]
        for m in range(i, k + 1)
    )
    if not disp:
        return None
    # first FVG in the leg (candle 1 at or after the sweep bar, candle 3 no later than k+1)
    fvg = None
    for c3 in range(i + 2, min(k + 2, len(c))):
        c1 = c3 - 2
        if sell and h[c3] < l[c1]:
            fvg = (float(h[c3]), float(l[c1]), c3)
            break
        if not sell and l[c3] > h[c1]:
            fvg = (float(h[c1]), float(l[c3]), c3)
            break
    if fvg is None:
        return None
    confirm_pos = max(k, fvg[2])
    confirmed_at = ctx.idx[confirm_pos] + M5
    extreme = float(h[i:confirm_pos + 1].max() if sell else l[i:confirm_pos + 1].min())
    mss_low = float(l[i:k + 1].min() if sell else h[i:k + 1].max())

    entry = fvg[1] if sell else fvg[0]
    stop = extreme + cfg["buffer"] if sell else extreme - cfg["buffer"]
    risk = (stop - entry) if sell else (entry - stop)
    if risk <= 0:
        return None
    leg = extreme - mss_low if sell else mss_low - extreme
    ote = ((mss_low + 0.62 * leg, mss_low + 0.79 * leg) if sell else (mss_low - 0.79 * leg, mss_low - 0.62 * leg))

    # targets: opposite-side liquidity below entry (sell) / above (buy)
    tgts, _ = ctx.live_levels(confirmed_at, "SSL" if sell else "BSL")
    tgts = sorted({(x.price, x.name) for x in tgts if (x.price < entry if sell else x.price > entry)},
                  reverse=sell)
    t1 = tgts[0] if tgts else (None, None)
    t2 = tgts[1] if len(tgts) > 1 else (None, None)
    rr = abs(entry - t1[0]) / risk if t1[0] is not None else None

    ok, info, reasons = bias_check(ctx, ts, direction, extreme, float(c[i]), swept)
    if rr is None or rr < C.MIN_RR:
        reasons.append(f"target 1 is only {rr:.1f}R (need {C.MIN_RR:g}R)" if rr else "no target found")
    if info["draw_price"] is not None and t2[0] is None:
        t2 = (info["draw_price"], info["draw"])

    sb = any(in_window(ts, a, b) for a, b in C.SILVER_BULLET)
    return Setup(
        symbol=symbol, direction=direction, killzone=kz, sweep_time=ts,
        swept=sorted({x.name for x in swept}), sweep_extreme=extreme,
        mss_time=ctx.idx[k], confirmed_at=confirmed_at, entry=float(entry),
        fvg=(fvg[0], fvg[1]), stop=float(stop),
        t1=t1[0], t1_name=t1[1], t2=t2[0], t2_name=t2[1], rr=rr,
        ote=(float(ote[0]), float(ote[1])),
        draw=info["draw"], draw_price=info["draw_price"], premium_discount=info["pd"],
        htf_array=info["htf"], smt=smt_divergence(ctx.df, partner, ts, direction) if partner is not None else None,
        silver_bullet=sb, valid=not reasons, reasons=reasons,
    )


# ---------------------------------------------------------------- watch list (sweep seen, no MSS yet)

def recent_sweeps(symbol: str, ctx: Context, now_pos: int, bars: int = 6):
    """Qualifying sweeps in the last `bars` bars that pass the bias check. Used for early 'watch' alerts."""
    out = []
    for i in range(max(25, now_pos - bars), now_pos):
        ts = ctx.idx[i]
        kz = killzone_of(ts)
        if kz is None:
            continue
        for direction in ("sell", "buy"):
            sell = direction == "sell"
            levels, adr = ctx.live_levels(ts, "BSL" if sell else "SSL")
            swept = [x for x in levels if (ctx.h[i] > x.price if sell else ctx.l[i] < x.price)]
            if not swept:
                continue
            lvl = max(x.price for x in swept) if sell else min(x.price for x in swept)
            closes = ctx.c[i:min(i + C.SWEEP_CLOSE_BACK_BARS, now_pos)]
            if not any((x < lvl) if sell else (x > lvl) for x in closes):
                continue
            extreme = float(ctx.h[i:now_pos].max() if sell else ctx.l[i:now_pos].min())
            ok, info, _ = bias_check(ctx, ts, direction, extreme, float(ctx.c[i]), swept)
            if ok:
                out.append(dict(symbol=symbol, direction=direction, killzone=kz, time=ts,
                                swept=sorted({x.name for x in swept}), extreme=extreme, **info))
    return out


# ---------------------------------------------------------------- outcome (replay only)

def simulate(ctx: Context, s: Setup) -> Setup:
    """Fill at entry within the expiry, then whichever of stop or target 1 is hit first.
    Same-bar stop and target counts as a loss. Open trades close at 11:30 NY."""
    sell = s.direction == "sell"
    p = ctx.pos(s.confirmed_at)
    expiry = s.confirmed_at + pd.Timedelta(minutes=C.ENTRY_EXPIRY_MIN)
    day_end = s.confirmed_at.normalize() + pd.Timedelta(hours=11, minutes=30)
    if s.confirmed_at >= day_end:
        day_end += pd.Timedelta(days=1)
    risk = abs(s.stop - s.entry)
    filled = False
    for m in range(p, len(ctx.c)):
        t = ctx.idx[m]
        if not filled:
            if t >= expiry:
                s.result, s.result_r = "not filled", 0.0
                return s
            if (ctx.c[m] > s.sweep_extreme) if sell else (ctx.c[m] < s.sweep_extreme):
                s.result, s.result_r = "cancelled", 0.0
                return s
            if (ctx.h[m] >= s.entry) if sell else (ctx.l[m] <= s.entry):
                filled = True
            else:
                continue
        if t >= day_end:
            r = ((s.entry - ctx.o[m]) if sell else (ctx.o[m] - s.entry)) / risk
            s.result, s.result_r = "time exit", round(r, 2)
            return s
        hit_stop = ctx.h[m] >= s.stop if sell else ctx.l[m] <= s.stop
        hit_t1 = s.t1 is not None and (ctx.l[m] <= s.t1 if sell else ctx.h[m] >= s.t1)
        if hit_stop:
            s.result, s.result_r = "loss", -1.0
            return s
        if hit_t1:
            s.result, s.result_r = "win", round(s.rr, 2)
            return s
    s.result = "open" if filled else "pending"
    return s
