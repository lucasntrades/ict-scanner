"""Live versions of the four strategies that survived the 3-year holdout test (see scanner/portfolio2.py).

S1 London breakout of 00-02 range, trend MA20, stop far side, exit 11:00      EURUSD, GBPUSD
S2 London breakout of Asia 20-00 range, trend MA50, stop mid, exit 16:00       GBPUSD, XAUUSD
S3 Gold momentum at 08:00 (vs 17:00 open), trend MA50, stop 0.5 ATR, exit 16:00 XAUUSD
S4 15-min impulse >= 0.12 ATR closing beyond yesterday's high/low, trend MA20,
   02:00-11:00, stop = far end of the impulse, target 2R, exit 16:00            all three
Alerts are labelled PAPER until a forward test proves them live.

17 Dec 2026 cost stress test (scanner/costs.py): the gold versions keep their edge with Maven commission,
slippage and 2x spreads, so gold (S3, S2, S4 on XAUUSD) is the CORE. S4 on EURUSD/GBPUSD lost at 2x spreads
and is switched off. S1 and S2 on EURUSD/GBPUSD stay as WATCH-ONLY until real Match-Trader spreads are known.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .ict import trading_date

FRESH = pd.Timedelta(minutes=30)
# S3 only on calm days: 14-day ATR below the 100-day ATR (chosen on 2016-20, held up 2021-26),
# and the stop moves to breakeven at +1R.
S3_MAX_ATR_RATIO = 1.0   # don't alert a signal older than this
S4_SYMBOLS = ("XAUUSD",)            # EURUSD/GBPUSD S4 dropped: no edge once real costs are charged

# Average R per trade over 3 years with realistic costs (spread + Maven commission + slippage), cost test 17 Dec
TESTED = {("S1", "EURUSD"): 0.12, ("S1", "GBPUSD"): 0.12, ("S2", "GBPUSD"): 0.15, ("S2", "XAUUSD"): 0.17,
          ("S3", "XAUUSD"): 0.13, ("S4", "XAUUSD"): 0.12}


def _t(day, hhmm, prev=False):
    t = pd.Timestamp(f"{day.date()} {hhmm}", tz=C.TZ)
    return t - pd.Timedelta(days=1) if prev else t


def _daily(df5):
    """Daily bars with the 17:00 NY rollover, from 5-min bars."""
    td = trading_date(df5.index)
    d = df5.groupby(td).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return d[d.index.dayofweek < 5]


def context(df5, daily_td, today):
    """Trend (MA20/MA50 from Twelve Data daily closes before today) and ATR14 / yesterday's H/L from 5-min bars."""
    out = {}
    d5 = _daily(df5)
    prior = d5[d5.index < today]
    out["days_5m"] = len(prior)
    if len(prior):
        out["pdh"], out["pdl"] = float(prior.high.iloc[-1]), float(prior.low.iloc[-1])

    def _atr(d):
        pc = d.close.shift(1)
        tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
        return float(tr.tail(14).mean())
    if len(prior) >= 15:
        out["atr"] = _atr(prior)
    elif daily_td is not None and len(daily_td[daily_td.index < today]) >= 15:
        out["atr"] = _atr(daily_td[daily_td.index < today])
    if daily_td is not None and len(daily_td[daily_td.index < today]) >= 101:
        dd = daily_td[daily_td.index < today]
        pc = dd.close.shift(1)
        tr = pd.concat([dd.high - dd.low, (dd.high - pc).abs(), (dd.low - pc).abs()], axis=1).max(axis=1)
        out["atr_ratio"] = float(tr.tail(14).mean() / tr.tail(100).mean())
    if daily_td is not None and len(daily_td):
        dd = daily_td[daily_td.index < today]
        if len(dd) >= 50:
            last = float(dd.close.iloc[-1])
            out["ma20"] = 1 if last > dd.close.tail(20).mean() else -1
            out["ma50"] = 1 if last > dd.close.tail(50).mean() else -1
    return out


def _sig(code, sym, side, t, entry, stop, target, exit_t, why):
    return dict(key=f"strat|{code}|{sym}|{t.date()}", code=code, symbol=sym, side=side, time=t.isoformat(),
                entry=float(entry), stop=float(stop), target=None if target is None else float(target),
                exit=exit_t.isoformat(), why=why, result=None, result_r=None)


def _breakout(code, sym, df, ctx, day, rng, prev_evening, trend_key, stop_kind, exit_hhmm):
    tr = ctx.get(trend_key)
    if tr is None:
        return None
    a, b = _t(day, rng[0], prev_evening), _t(day, rng[1])
    r = df[(df.index >= a) & (df.index < b)]
    if len(r) < 12:
        return None
    hh, ll = r.high.max(), r.low.min()
    w = df[(df.index >= _t(day, "02:00")) & (df.index < _t(day, "05:00"))]
    for t, bar in w.iterrows():
        side = 1 if bar.close > hh else -1 if bar.close < ll else 0
        if side:
            if side != tr:
                continue   # backtest takes the first break in the trend direction
            stop = (ll if side > 0 else hh) if stop_kind == "far" else (hh + ll) / 2
            return _sig(code, sym, side, t + pd.Timedelta(minutes=5), bar.close, stop, None, _t(day, exit_hhmm),
                        f"5-min close {'above' if side > 0 else 'below'} the {rng[0]}-{rng[1]} range "
                        f"({hh:.5g} / {ll:.5g}), with the daily trend ({trend_key.upper()})")
    return None


def check(sym, df, daily_td, now):
    """Signals for today on closed 5-min bars (NY time index)."""
    today = trading_date(pd.DatetimeIndex([now]))[0]
    day = pd.Timestamp(today)
    ctx = context(df, daily_td, today)
    out = []
    if sym in ("EURUSD", "GBPUSD"):
        out.append(_breakout("S1", sym, df, ctx, day, ("00:00", "02:00"), False, "ma20", "far", "11:00"))
    if sym in ("GBPUSD", "XAUUSD"):
        out.append(_breakout("S2", sym, df, ctx, day, ("20:00", "00:00"), True, "ma50", "mid", "16:00"))
    if sym == "XAUUSD" and ctx.get("ma50") and ctx.get("atr"):
        t8 = _t(day, "08:00")
        o17 = df[df.index >= _t(day, "17:00", True)]
        at8 = df[df.index >= t8]
        if len(o17) and len(at8) and at8.index[0] - t8 < pd.Timedelta(minutes=10):
            mv = at8.open.iloc[0] - o17.open.iloc[0]
            side = int(np.sign(mv))
            ratio = ctx.get("atr_ratio")
            if side and side == ctx["ma50"] and ratio is None:
                print("S3 skipped: not enough daily history for the calm-day filter (ATR14/ATR100)")
            elif side and side == ctx["ma50"] and ratio >= S3_MAX_ATR_RATIO:
                print(f"S3 skipped by the calm-day filter: ATR14/ATR100 = {ratio:.2f}")
            elif side and side == ctx["ma50"]:
                e = at8.open.iloc[0]
                sg = _sig("S3", sym, side, t8, e, e - side * 0.5 * ctx["atr"], None, _t(day, "16:00"),
                          f"gold is {'up' if side > 0 else 'down'} {abs(mv):.2f} since 17:00 yesterday, "
                          f"with the 50-day trend; calm-day filter passed (ATR14/ATR100 = {ratio:.2f})")
                sg["be"] = 1.0
                out.append(sg)
    if sym in S4_SYMBOLS and ctx.get("ma20") and ctx.get("atr") and "pdh" in ctx:
        w = df[(df.index >= _t(day, "02:00")) & (df.index < _t(day, "11:00"))]
        full = df[df.index >= _t(day, "17:00", True)]
        for t, bar in w.iterrows():
            i = full.index.get_loc(t)
            if i < 2:
                continue
            k = full.iloc[i - 2:i + 1]
            mv = bar.close - k.open.iloc[0]
            if abs(mv) < 0.12 * ctx["atr"]:
                continue
            side = 1 if mv > 0 else -1
            lv = ctx["pdh"] if side > 0 else ctx["pdl"]
            if (bar.close - lv) * side <= 0 or side != ctx["ma20"]:
                continue
            stop = k.low.min() if side > 0 else k.high.max()
            e = bar.close
            out.append(_sig("S4", sym, side, t + pd.Timedelta(minutes=5), e, stop, e + side * 2 * abs(e - stop),
                            _t(day, "16:00"), f"fast {abs(mv):.5g} move in 15 min through yesterday's "
                            f"{'high' if side > 0 else 'low'} {lv:.5g}, with the 20-day trend"))
            break
    return [s for s in out if s]


def outcome(sig, df, now):
    """Walk 5-min bars after entry. Returns (result text, R) or None while still open."""
    t0, ex = pd.Timestamp(sig["time"]), pd.Timestamp(sig["exit"])
    side, e, s, tg = sig["side"], sig["entry"], sig["stop"], sig["target"]
    risk = abs(e - s)
    if risk <= 0:
        return ("invalid", 0.0)
    be_at = e + side * sig["be"] * risk if sig.get("be") else None
    moved = False
    for t, bar in df[(df.index >= t0) & (df.index < ex)].iterrows():
        if (side > 0 and bar.low <= s) or (side < 0 and bar.high >= s):
            return (f"stopped at breakeven at {t:%H:%M} NY", 0.0) if moved else (f"stopped out at {t:%H:%M} NY", -1.0)
        if be_at is not None and not moved and ((side > 0 and bar.high >= be_at) or (side < 0 and bar.low <= be_at)):
            s, moved = e, True
        if tg is not None and ((side > 0 and bar.high >= tg) or (side < 0 and bar.low <= tg)):
            return (f"target hit at {t:%H:%M} NY", 2.0)
    if now >= ex:
        last = df[df.index < ex]
        if not len(last):
            return None
        r = side * (last.close.iloc[-1] - e) / risk
        return (f"closed at {ex:%H:%M} NY at {last.close.iloc[-1]:.5g}", round(float(r), 2))
    return None


NAMES = {"S1": "London breakout (00-02 range)", "S2": "London breakout (Asia range)",
         "S3": "Gold NY momentum", "S4": "Impulse through yesterday's high/low"}


def message(sig):
    from .alerts import fmt
    sym, side = sig["symbol"], sig["side"]
    tgt = f"Target: {fmt(sym, sig['target'])} (2R)" if sig["target"] else f"No target: close at {pd.Timestamp(sig['exit']):%H:%M} NY"
    core = sym == "XAUUSD"
    tag = "🥇 GOLD CORE" if core else "👀 WATCH ONLY"
    r = TESTED.get((sig["code"], sym), 0.0)
    note = ("Tested on 2021-26 data the filter never saw: +0.145R a trade (calm-day filter + breakeven at +1R)."
            if sig["code"] == "S3" else None) or (f"Tested 3 years with full costs: {r:+.2f}R a trade, holds up with double spreads." if core else
            f"Tested 3 years: {r:+.2f}R a trade, but almost nothing is left if spreads are double what we assumed.")
    return (f"📈 PAPER signal · {tag} · {sig['code']} {NAMES[sig['code']]}\n"
            f"{sym} {'BUY' if side > 0 else 'SELL'} at about {fmt(sym, sig['entry'])} ({pd.Timestamp(sig['time']):%H:%M} NY)\n"
            f"Stop: {fmt(sym, sig['stop'])}\n{tgt}\n"
            + (f"At +1R ({fmt(sym, sig['entry'] + side * sig['be'] * abs(sig['entry'] - sig['stop']))}) move your stop to "
               f"breakeven ({fmt(sym, sig['entry'])}).\n" if sig.get("be") else "")
            + f"Why: {sig['why']}.\n"
            f"{note}\nForward test: paper only, don't trade it with real money yet.")
