"""Swing setups from the 18 Dec 2026 big-move study (scanner/bigmove.py, plan doc
https://claude.ai/artifact/ECMH44pV33zQDU4DnHfFVK). About 1-2 alerts a week, all PAPER until the forward test.

A1 Gold weekly breakout: Mon-Wed, first 1h close above last week's high -> buy, stop 0.75 x ATR20, exit Fri 15:00 NY.
A2 Gold 20-day breakout: daily close above the prior 20-day high -> buy, stop 2 x ATR20, trail 2 x ATR under the
   highest high, max 20 days.
A3 Gold trend dip: close > SMA100, SMA20 > SMA100, RSI(2) < 10 -> buy, stop 2.5 x ATR20, target 3R, max 10 days.
   A1 only when gold closed above its 200-day average (round 12).
B  Index weekly-low stop-run (only above the 200-day average, round 12): Mon-Wed, price dips below last week's low (by at most 1 x ATR20) and a 1h candle
   closes back above it -> buy, stop = dip low - 0.1 x ATR20, exit Fri 15:00 NY.
   Twelve Data's free plan has no index CFDs, so US500 and US100 are read from SPY and QQQ (US cash hours only)
   and the stop is given as a % distance to copy onto the CFD chart. DAX has no free feed: a Monday reminder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ROLL = pd.Timedelta(hours=7)          # forex week/day starts 17:00 NY
MEL = "Australia/Melbourne"
PROXY = {"US500": "SPY", "US100": "QQQ"}
TESTED = {"A1": "+0.34R a trade (gold, 2019-2026, with the 200-day filter)", "A2": "+0.40R a trade (gold, 2016-2026, 72 trades)",
          "A3": "+0.15R a trade (gold, 2016-2026, 122 trades)",
          "B": "+0.4-0.7R a trade on US500/US100/DAX with the 200-day filter (2019-2026, ~9 trades a year each)"}
RISK_PCT = 0.75


def week_id(idx: pd.DatetimeIndex) -> pd.PeriodIndex:
    return (idx + ROLL).tz_localize(None).to_period("W-SUN")


def week_day(ts: pd.Timestamp) -> int:
    """0 = Monday of the forex week (Sunday 17:00 NY onward)."""
    return (ts + ROLL).dayofweek


def friday_exit(now: pd.Timestamp) -> pd.Timestamp:
    d = (now + ROLL).normalize().tz_localize(None)
    fri = d + pd.Timedelta(days=4 - d.dayofweek)
    return pd.Timestamp(f"{fri.date()} 15:00", tz=C.TZ)


def mel(t: pd.Timestamp) -> str:
    return t.tz_convert(MEL).strftime("%a %-I%p Melbourne").replace("AM", "am").replace("PM", "pm")


def atr20(d: pd.DataFrame) -> float | None:
    if d is None or len(d) < 21:
        return None
    pc = d.close.shift(1)
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return float(tr.tail(20).mean())


def rsi2(close: pd.Series) -> float:
    dif = close.diff()
    up, dn = dif.clip(lower=0).tail(2).mean(), (-dif.clip(upper=0)).tail(2).mean()
    return 100.0 if dn == 0 else float(100 - 100 / (1 + up / dn))


def hourly(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    h = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return h[h.index + pd.Timedelta(hours=1) <= now]


def _sig(code, market, entry, stop, exit_t, why, target=None, trail=None, extra=None):
    return dict(key=None, code=code, market=market, entry=float(entry), stop=float(stop), exit=exit_t.isoformat(),
                target=None if target is None else float(target), trail=trail, why=why, extra=extra)


def weekly_breakout(df5: pd.DataFrame, daily: pd.DataFrame | None, now: pd.Timestamp):
    """A1 on gold 5-min bars (NY time). Returns a signal dict or None."""
    if week_day(now) > 2:
        return None
    wk = week_id(df5.index)
    cur = week_id(pd.DatetimeIndex([now]))[0]
    prev = df5[wk == cur - 1]
    if not len(prev) or df5.index[0] > prev.index[0] - pd.Timedelta(hours=1):
        return None   # need the whole of last week
    pwh = float(prev.high.max())
    h = hourly(df5[wk == cur], now)
    h = h.loc[np.array([week_day(t) <= 2 for t in h.index], dtype=bool)]
    above = h[h.close > pwh]
    if not len(h) or not len(above) or above.index[0] < h.index[-min(3, len(h))]:
        return None   # only the first close above, and only while it's one of the last 3 closed hours
    dd = daily[daily.index < now.tz_localize(None).normalize()] if daily is not None else None
    atr = atr20(dd) if dd is not None else None
    if not atr:
        return None
    # Round 12: only in a gold uptrend (close above the 200-day average): +0.34R vs +0.30R, better 2019-21
    if len(dd) < 200 or float(dd.close.iloc[-1]) <= float(dd.close.tail(200).mean()):
        print("swing A1: gold breakout skipped, gold is below its 200-day average (or <200 days of data)")
        return None
    e = float(df5.close.iloc[-1])
    return _sig("A1", "XAUUSD", e, e - 0.75 * atr, friday_exit(now),
                f"1-hour close {above.close.iloc[0]:.2f} above last week's high {pwh:.2f}")


def daily_gold(daily: pd.DataFrame | None, price: float, now: pd.Timestamp):
    """A2 and A3 from completed daily bars (Twelve Data, NY dates)."""
    out = []
    if daily is None:
        return out
    d = daily[daily.index < now.tz_localize(None).normalize()]
    if len(d) < 101:
        return out
    atr = atr20(d)
    c = d.close
    last = float(c.iloc[-1])
    if last > float(d.high.iloc[-21:-1].max()):
        stop = price - 2 * atr
        out.append(_sig("A2", "XAUUSD", price, stop, now + pd.Timedelta(days=28),
                        f"daily close {last:.2f} above the 20-day high {float(d.high.iloc[-21:-1].max()):.2f}",
                        trail=2 * atr))
    sma100, sma20, r2 = float(c.tail(100).mean()), float(c.tail(20).mean()), rsi2(c.tail(3))
    if last > sma100 and sma20 > sma100 and r2 < 10:
        stop = price - 2.5 * atr
        out.append(_sig("A3", "XAUUSD", price, stop, now + pd.Timedelta(days=14),
                        f"uptrend (close {last:.2f} > 100-day avg {sma100:.2f}, 20-day > 100-day) with RSI(2) {r2:.0f}",
                        target=price + 3 * (price - stop)))
    return out


def stop_run(market: str, h: pd.DataFrame, now: pd.Timestamp, above_sma200: bool | None = True):
    """B on proxy 1h bars (NY time, closed bars only). Round 12: only when the index is above its 200-day average
    (fixes 2022; 97% of 720 long variants were positive on 6 indices, every short variant lost)."""
    if week_day(now) > 2 or len(h) < 60 or not above_sma200:
        return None
    wk = week_id(h.index)
    cur = week_id(pd.DatetimeIndex([now]))[0]
    prev = h[wk == cur - 1]
    this = h[wk == cur]
    this = this.loc[np.array([week_day(t) <= 2 for t in this.index], dtype=bool)]
    if not len(prev) or len(this) < 2:
        return None
    pwl = float(prev.low.min())
    d = h.groupby(h.index.date).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    atr = atr20(d.iloc[:-1])
    if not atr:
        return None
    below = np.flatnonzero(this.low.to_numpy() < pwl)
    if not len(below):
        return None
    first = below[0]
    after = this.iloc[first:]
    back = np.flatnonzero(after.close.to_numpy() > pwl)
    if not len(back) or back[0] < len(after) - 3:
        return None   # the first close back above this week, seen within 3 closed hours
    dip = float(after.low.iloc[: back[0] + 1].min())
    if pwl - dip > atr:
        return None
    e = float(after.close.iloc[-1])
    if e < dip:
        return None
    stop = dip - 0.1 * atr
    return _sig("B", market, e, stop, friday_exit(now),
                f"{PROXY[market]} dipped to {dip:.2f} under last week's low {pwl:.2f} and closed back above",
                extra={"pct": (e - stop) / e * 100, "proxy": PROXY[market]})


NAMES = {"A1": "Gold weekly breakout", "A2": "Gold 20-day breakout", "A3": "Gold trend dip",
         "B": "Weekly-low stop-run"}


def message(sg: dict, now: pd.Timestamp) -> str:
    ex = pd.Timestamp(sg["exit"])
    risk = sg["entry"] - sg["stop"]
    if sg["code"] == "B":
        p = sg["extra"]["pct"]
        lines = [f"📈 SWING PAPER · {NAMES['B']} · {sg['market']} BUY",
                 f"Read from {sg['extra']['proxy']} (Twelve Data has no {sg['market']} feed). On your {sg['market']} chart:",
                 f"1. Buy at market now.",
                 f"2. Stop {p:.2f}% below your entry (for example 6,000 → {6000 * (1 - p / 100):,.0f}).",
                 f"3. No target. Close it Friday 3pm NY ({mel(ex)}).",
                 f"Why: {sg['why']}."]
    else:
        lines = [f"📈 SWING PAPER · {NAMES[sg['code']]} · GOLD BUY",
                 f"1. Buy at about {sg['entry']:.2f}.",
                 f"2. Stop {sg['stop']:.2f} (${risk:.2f} away)."]
        if sg["code"] == "A1":
            lines.append(f"3. No target. Close it Friday 3pm NY ({mel(ex)}).")
        elif sg["code"] == "A2":
            lines.append(f"3. No target. Each day, raise the stop to the highest high since entry minus "
                         f"${sg['trail']:.2f}. Close after 20 trading days if still open.")
        else:
            lines.append(f"3. Target {sg['target']:.2f} (3R). Close after 10 trading days if neither is hit.")
        lines.append(f"Why: {sg['why']}.")
    lines.append(f"Size: {RISK_PCT}% of the account on the stop distance.")
    lines.append(f"Tested: {TESTED[sg['code']]}. Forward test: paper first.")
    return "\n".join(lines)


def _above_sma200(st, td, now, fetch_daily):
    """Daily close vs 200-day average for a proxy, fetched once a day (1 Twelve Data credit)."""
    cache = st.setdefault("swing_sma200", {})
    day = str(now.date())
    if cache.get(td, {}).get("day") != day:
        if fetch_daily is None:
            return None
        try:
            d = fetch_daily(td)
            d = d[d.index.tz_localize(None).normalize() < now.tz_localize(None).normalize()]
            ok = len(d) >= 200 and float(d.close.iloc[-1]) > float(d.close.tail(200).mean())
        except Exception as e:
            print(f"swing: {td} daily fetch failed: {e}")
            return None
        cache[td] = {"day": day, "up": bool(ok)}
    return cache[td]["up"]


def check(st: dict, frames: dict, dailies: dict, now: pd.Timestamp, fetch=None, send=None, fetch_daily=None) -> list[dict]:
    """Run once per hour. fetch(td_symbol) returns 1h bars; send(text) returns True when delivered."""
    hour_key = f"{now:%Y-%m-%d %H}"
    if st.get("swing_hour") == hour_key:
        return []
    st["swing_hour"] = hour_key
    sent = st.setdefault("sent", {})
    wk = str(week_id(pd.DatetimeIndex([now]))[0])
    sigs = []
    gold = frames.get("XAUUSD")
    if gold is not None and len(gold):
        sg = weekly_breakout(gold, dailies.get("XAUUSD"), now)
        if sg:
            sg["key"] = f"swing|A1|{wk}"
            sigs.append(sg)
        for sg in daily_gold(dailies.get("XAUUSD"), float(gold.close.iloc[-1]), now):
            # one position at a time per setup, like the backtest: no repeat until the max hold has passed
            last = st.get("swing_last", {}).get(sg["code"])
            if last and now < pd.Timestamp(last) + pd.Timedelta(days=28 if sg["code"] == "A2" else 14):
                continue
            sg["key"] = f"swing|{sg['code']}|{now.tz_localize(None).normalize().date()}"
            sigs.append(sg)
    # index proxies trade 09:30-16:00 NY; only Mon-Wed matters
    if fetch is not None and week_day(now) <= 2 and now.dayofweek < 5 and 10 <= now.hour <= 17:
        for market, td in PROXY.items():
            try:
                h = hourly(fetch(td), now)
            except Exception as e:
                print(f"swing: {td} fetch failed: {e}")
                continue
            sg = stop_run(market, h, now, _above_sma200(st, td, now, fetch_daily))
            if sg:
                sg["key"] = f"swing|B|{market}|{wk}"
                sigs.append(sg)
    out = []
    for sg in sigs:
        if sg["key"] in sent:
            continue
        if send is None or send(message(sg, now)):
            sent[sg["key"]] = now.isoformat()
            st.setdefault("swing_last", {})[sg["code"] if sg["code"] != "B" else f"B{sg['market']}"] = now.isoformat()
            out.append(sg)
    # DAX: no free feed, so a Monday reminder with the rule
    dk = f"swing|DAXnote|{wk}"
    if week_day(now) == 0 and now.hour >= 2 and dk not in sent and send is not None:
        if send("👀 DAX this week (no live feed, so this one is on you): put a price alert at LAST WEEK'S LOW on "
                "your GER40 chart. If price dips below it Mon-Wed and a 1-hour candle closes back above, buy. "
                "Stop just under the dip low. Close Friday 3pm NY. Skip it if the dip is huge (more than a "
                "normal day's range). Tested +0.36R a trade 2019-2026. Paper first."):
            sent[dk] = now.isoformat()
    return out
