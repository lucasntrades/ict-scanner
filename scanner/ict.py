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
    model: str = "Market maker / 2022 model"
    grade: str = "B"
    score: int = 0
    confluences: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    lots: float = 0.0
    result: str | None = None
    result_r: float | None = None

    def key(self) -> str:
        # one setup per entry gap
        return f"{self.symbol}|{self.direction}|{self.fvg[0]:.5f}|{self.fvg[1]:.5f}"

    def as_dict(self):
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, pd.Timestamp):
                d[k] = v.isoformat()
        return d


# ---------------------------------------------------------------- context per trading day

def _load_user_levels():
    import json, os
    p = os.environ.get("LEVELS_FILE", "levels.json")
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return []


USER_LEVELS = _load_user_levels()


class Context:
    """Precomputed levels and HTF arrays for one symbol."""

    def __init__(self, df5: pd.DataFrame, daily_ext: pd.DataFrame | None = None, symbol: str | None = None):
        self.symbol = symbol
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

        self.m15_levels.sort(key=lambda x: x.avail)
        self._m15_avail = pd.DatetimeIndex([x.avail for x in self.m15_levels])
        self.htf_fvgs.sort(key=lambda g: g["avail"])
        self._fvg_avail = pd.DatetimeIndex([g["avail"] for g in self.htf_fvgs])
        self._day_cache: dict = {}
        self._lv_cache: dict = {}
        self._fvg_cache: dict = {}

    def midnight_open(self, ts: pd.Timestamp):
        m = ts.normalize()
        p = self.pos(m)
        if p < len(self.idx) and self.idx[p] <= ts and self.idx[p] - m < pd.Timedelta(minutes=30):
            return float(self.o[p])
        return None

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
        # Lucas's own marked levels (levels.json): a sell level is buy-side liquidity above, a buy level sell-side below
        for u in USER_LEVELS:
            if u["symbol"] != self.symbol:
                continue
            exp = pd.Timestamp(u.get("expires", "2100-01-01")).tz_localize(C.TZ) if "expires" in u else None
            if exp is not None and day_start > exp:
                continue
            side = "BSL" if u["side"] == "sell" else "SSL"
            lv.append(Level(f"your level {u.get('note', '')}".strip(), float(u["price"]), side, day_start, True))
        self._day_cache[td] = (lv, adr)
        return lv, adr

    def live_levels(self, t: pd.Timestamp, side: str, lookback_days: int = 3):
        key = (t, side, lookback_days)
        if key in self._lv_cache:
            return self._lv_cache[key]
        td = trading_date(pd.DatetimeIndex([t]))[0]
        lv, adr = self.day_levels(td)
        cutoff = t - pd.Timedelta(days=lookback_days)
        cands = [x for x in lv if x.side == side and x.avail <= t]
        a = self._m15_avail.searchsorted(cutoff)
        b = self._m15_avail.searchsorted(t, side="right")
        cands += [x for x in self.m15_levels[a:b] if x.side == side]
        out = ([x for x in cands if not self.taken(x, t)], adr)
        self._lv_cache[key] = out
        return out

    def open_htf_fvgs(self, t: pd.Timestamp):
        if t in self._fvg_cache:
            return self._fvg_cache[t]
        out = []
        a = self._fvg_avail.searchsorted(t - pd.Timedelta(days=120))
        b = self._fvg_avail.searchsorted(t, side="right")
        for g in self.htf_fvgs[a:b]:
            a, b = self.pos(g["avail"]), self.pos(t)
            if b > a:
                # filled once price trades fully through the gap
                if g["dir"] == "bear" and self.h[a:b].max() >= g["hi"]:
                    continue
                if g["dir"] == "bull" and self.l[a:b].min() <= g["lo"]:
                    continue
            out.append(g)
        self._fvg_cache[t] = out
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

SCAN_FROM, SCAN_TO = "01:00", "16:00"   # look for setups London to NY PM; outside killzones = risky


def find_setups(symbol: str, df5: pd.DataFrame, daily_ext: pd.DataFrame | None = None,
                partner: pd.DataFrame | None = None, since: pd.Timestamp | None = None,
                ctx: Context | None = None) -> list[Setup]:
    ctx = ctx or Context(df5, daily_ext, symbol)
    cfg = C.SYMBOLS[symbol]
    n = len(df5)
    found: dict[str, Setup] = {}
    start = 0 if since is None else ctx.pos(since)
    for i in range(max(start, 25), n):
        ts = ctx.idx[i]
        if ts.day_of_week >= 5 or not in_window(ts, SCAN_FROM, SCAN_TO):
            continue
        for direction in ("sell", "buy"):
            for s in (_mmxm(ctx, symbol, cfg, i, direction, partner),
                      _silver_bullet(ctx, symbol, cfg, i, direction, partner)):
                if s is None:
                    continue
                old = found.get(s.key())
                if old is None or GRADE_RANK[s.grade] < GRADE_RANK[old.grade]:
                    found[s.key()] = s
    return sorted(found.values(), key=lambda s: s.confirmed_at)


def _first_fvg(ctx, sell, a, b):
    """First FVG of the given direction with candle 3 in [a, b)."""
    h, l = ctx.h, ctx.l
    for c3 in range(max(a, 2), min(b, len(h))):
        c1 = c3 - 2
        if sell and h[c3] < l[c1]:
            return (float(h[c3]), float(l[c1]), c3, c1)
        if not sell and l[c3] > h[c1]:
            return (float(h[c1]), float(l[c3]), c3, c1)
    return None


def _swept(ctx, i, sell):
    levels, adr = ctx.live_levels(ctx.idx[i], "BSL" if sell else "SSL")
    sw = [x for x in levels if (ctx.h[i] > x.price if sell else ctx.l[i] < x.price)]
    return sw, adr


def _closed_back(ctx, i, sell, swept):
    lvl = max(x.price for x in swept) if sell else min(x.price for x in swept)
    j_end = min(i + C.SWEEP_CLOSE_BACK_BARS, len(ctx.c))
    return any((ctx.c[j] < lvl if sell else ctx.c[j] > lvl) for j in range(i, j_end))


def _mmxm(ctx: Context, symbol, cfg, i, direction, partner):
    """Market maker model / ICT 2022 model: sweep -> MSS with displacement -> FVG."""
    sell = direction == "sell"
    h, l, c, o = ctx.h, ctx.l, ctx.c, ctx.o
    swept, adr = _swept(ctx, i, sell)
    if not swept or not adr or not _closed_back(ctx, i, sell, swept):
        return None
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
    fvg = _first_fvg(ctx, sell, i + 2, k + 2)
    if fvg is None:
        return None
    return _evaluate(ctx, symbol, cfg, direction, "Market maker / 2022 model", i, swept, adr, k, fvg, ref, partner)


def _silver_bullet(ctx: Context, symbol, cfg, i, direction, partner):
    """Silver Bullet: inside 03-04, 10-11 or 14-15 NY, the first FVG after liquidity was swept
    (since midnight) on the opposite side. Here i is the FVG's candle 3."""
    ts = ctx.idx[i]
    if not any(in_window(ts, a, b) for a, b in C.SILVER_BULLET):
        return None
    sell = direction == "sell"
    fvg = _first_fvg(ctx, sell, i, i + 1)
    if fvg is None:
        return None
    # FVG must be the first of its direction since the window opened
    win_start = next(ts.normalize() + pd.Timedelta(hours=_t(a).hour, minutes=_t(a).minute)
                     for a, b in C.SILVER_BULLET if in_window(ts, a, b))
    if _first_fvg(ctx, sell, ctx.pos(win_start) + 2, i) is not None:
        return None
    # find the sweep: the most recent bar since midnight that took liquidity on the other side
    midnight = ts.normalize()
    for j in range(i - 1, max(ctx.pos(midnight), 25) - 1, -1):
        swept, adr = _swept(ctx, j, sell)
        if swept and adr and _closed_back(ctx, j, sell, swept):
            # the sweep extreme must still hold (no close beyond it since)
            ext = ctx.h[j:i + 1].max() if sell else ctx.l[j:i + 1].min()
            if (ctx.c[j:i + 1].max() > ext) if sell else (ctx.c[j:i + 1].min() < ext):
                return None
            refs = [s for s in (ctx.m5_sw_lo if sell else ctx.m5_sw_hi) if s + 1 <= j - 1]
            return _evaluate(ctx, symbol, cfg, direction, "Silver Bullet", j, swept, adr, None, fvg,
                             refs[-1] if refs else None, partner)
    return None


STRONG_LEVELS = ("previous week", "IPDA", "daily swing", "daily", "4H", "your level")
GRADE_RANK = {"A+": 0, "A": 1, "B": 2, "Risky": 3, "Skip": 4}


def lot_size(symbol, entry, stop, risk_usd=C.RISK_USD):
    dist = abs(entry - stop)
    if symbol == "XAUUSD":
        per_lot = dist * 100           # 100 oz per lot
    else:
        per_lot = dist / 0.0001 * 10   # $10 per pip per lot (USD-quoted pairs)
    return risk_usd / per_lot if per_lot > 0 else 0.0


def _evaluate(ctx, symbol, cfg, direction, model, i, swept, adr, k, fvg, ref, partner):
    sell = direction == "sell"
    h, l, c, o = ctx.h, ctx.l, ctx.c, ctx.o
    ts = ctx.idx[i]
    confirm_pos = fvg[2] if k is None else max(k, fvg[2])
    confirmed_at = ctx.idx[confirm_pos] + M5
    extreme = float(h[i:confirm_pos + 1].max() if sell else l[i:confirm_pos + 1].min())
    leg_end = float(l[i:confirm_pos + 1].min() if sell else h[i:confirm_pos + 1].max())
    lo_f, hi_f = fvg[0], fvg[1]
    entry = {"far": hi_f if sell else lo_f, "near": lo_f if sell else hi_f, "ce": (lo_f + hi_f) / 2}[C.ENTRY_MODE]
    stop = extreme + cfg["buffer"] if sell else extreme - cfg["buffer"]
    risk = (stop - entry) if sell else (entry - stop)
    if risk <= 0:
        return None
    leg = abs(extreme - leg_end)
    ote = ((leg_end + 0.62 * leg, leg_end + 0.79 * leg) if sell else (leg_end - 0.79 * leg, leg_end - 0.62 * leg))

    tgts, _ = ctx.live_levels(confirmed_at, "SSL" if sell else "BSL")
    tgts = sorted({(x.price, x.name) for x in tgts if (x.price < entry if sell else x.price > entry)}, reverse=sell)
    min_dist = C.MIN_TARGET[symbol]
    # target 1: nearest liquidity at least the minimum distance away
    far = [t for t in tgts if abs(entry - t[0]) >= min_dist]
    t1 = far[0] if far else (None, None)
    t2 = far[1] if len(far) > 1 else (None, None)
    rr = abs(entry - t1[0]) / risk if t1[0] is not None else None

    ok, info, bias_fails = bias_check(ctx, ts, direction, extreme, float(c[i]), swept)
    if info["draw_price"] is not None and t2[0] is None:
        t2 = (info["draw_price"], info["draw"])

    kz = killzone_of(ts) or killzone_of(ctx.idx[fvg[2]])
    fails, warns, conf = list(bias_fails), [], []

    # ---- hard requirements (any failure -> not A-grade)
    if kz is None:
        fails.append("outside your London / NY AM killzones")
    if rr is None:
        fails.append("no liquidity target far enough away")
    elif rr < C.MIN_RR:
        fails.append(f"target 1 only {rr:.1f}R (need {C.MIN_RR:g}R)")
    lots = lot_size(symbol, entry, stop)
    if lots < 0.01:
        fails.append(f"stop too wide: $25 risk is under the 0.01 lot minimum")
    disp_bodies = [ctx.body[m] / ctx.avg_body[m] for m in range(i, confirm_pos + 1)
                   if ctx.avg_body[m] > 0 and (c[m] < o[m] if sell else c[m] > o[m])]
    disp = max(disp_bodies) if disp_bodies else 0
    if disp < C.DISPLACEMENT_MULT:
        fails.append("no displacement (weak move away from the sweep)")

    # ---- confluences
    smt = smt_divergence(ctx.df, partner, ts, direction) if partner is not None else None
    if smt:
        conf.append("SMT divergence")
    sb = any(in_window(ctx.idx[fvg[2]], a, b) for a, b in C.SILVER_BULLET)
    if sb:
        conf.append("Silver Bullet hour")
    if disp >= 2.5:
        conf.append("strong displacement")
    if (info["htf"] or "").startswith(STRONG_LEVELS) or any(x.name.startswith(STRONG_LEVELS) for x in swept):
        conf.append("swept a major level (weekly, IPDA, daily or 4H)")
    lo_ote, hi_ote = min(ote), max(ote)
    if fvg[0] <= hi_ote and fvg[1] >= lo_ote:
        conf.append("FVG inside OTE 62-79%")
    if ref is not None:
        # breaker: the last opposite candle at the swing that the MSS broke
        cand = [m for m in range(max(ref - 2, 0), ref + 1) if (c[m] < o[m] if sell else c[m] > o[m])]
        if cand:
            b = cand[-1]
            if fvg[0] <= h[b] and fvg[1] >= l[b]:
                conf.append("Unicorn (breaker + FVG)")
    mo = ctx.midnight_open(ts)
    if mo is not None:
        if (entry > mo) if sell else (entry < mo):
            conf.append(f"entry {'above' if sell else 'below'} midnight open")
        else:
            warns.append(f"entry is {'below' if sell else 'above'} the midnight open (buying high / selling low for the day)")
    if kz == "London" and any(x.name.startswith("Asia") for x in swept):
        conf.append("Judas swing (Asia range raided at London)")
    if kz == "NY AM" and any(x.name.startswith("London") for x in swept):
        conf.append("London range raided at NY")

    # ---- soft warnings
    pip = cfg["pip"]
    if risk / pip < (3 if symbol != "XAUUSD" else 15):
        warns.append(f"very tight stop ({risk / pip:.0f} pips): spread can take it out")
    if ts.day_of_week == 4 and ts.hour >= 10:
        warns.append("Friday after 10:00 NY: weekly profit-taking, moves often reverse")
    if ts.day_of_week == 0 and kz == "London":
        warns.append("Monday London: the week's range is still forming")
    if t1[0] is not None:
        moved = (entry - c[confirm_pos]) if sell else (c[confirm_pos] - entry)
        if moved > 0.5 * abs(entry - t1[0]):
            warns.append("price already ran half way to target 1: the limit may never fill")

    score = sum(1 for x in conf if not x.startswith(C.UNSCORED))
    if not fails:
        grade = "A+" if score >= C.SCORE_A_PLUS else "A" if score >= C.SCORE_A else "B"
    elif len(fails) <= 2 and rr is not None and rr >= 1.5 and score >= C.SCORE_A:
        grade = "Risky"
    else:
        grade = "Skip"

    return Setup(
        symbol=symbol, direction=direction, killzone=kz or "outside killzone", model=model, sweep_time=ts,
        swept=sorted({x.name for x in swept}), sweep_extreme=extreme,
        mss_time=ctx.idx[k] if k is not None else ctx.idx[fvg[2]], confirmed_at=confirmed_at, entry=float(entry),
        fvg=(fvg[0], fvg[1]), stop=float(stop),
        t1=t1[0], t1_name=t1[1], t2=t2[0], t2_name=t2[1], rr=rr,
        ote=(float(ote[0]), float(ote[1])),
        draw=info["draw"], draw_price=info["draw_price"], premium_discount=info["pd"],
        htf_array=info["htf"], smt=smt, silver_bullet=sb,
        valid=grade in ("A+", "A"), reasons=fails, grade=grade, score=score,
        confluences=conf, warnings=warns, lots=round(lots, 2),
    )


# ---------------------------------------------------------------- watch list (sweep seen, no MSS yet)

def recent_sweeps(symbol: str, ctx: Context, now_pos: int, bars: int = 6, major_only: bool = True):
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
            major = any(x.name.startswith(STRONG_LEVELS) for x in swept) or (info["htf"] or "").startswith(STRONG_LEVELS)
            if ok and (major or not major_only):
                out.append(dict(symbol=symbol, direction=direction, killzone=kz, time=ts,
                                swept=sorted({x.name for x in swept}), extreme=extreme, **info))
    return out


# ---------------------------------------------------------------- outcome (replay only)

def simulate(ctx: Context, s: Setup, expiry_min: int | None = None) -> Setup:
    """Fill at entry within the expiry, then whichever of stop or target 1 is hit first.
    Same-bar stop and target counts as a loss. Open trades close at 11:30 NY."""
    sell = s.direction == "sell"
    p = ctx.pos(s.confirmed_at)
    expiry = s.confirmed_at + pd.Timedelta(minutes=expiry_min or C.ENTRY_EXPIRY_MIN)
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
