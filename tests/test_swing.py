import numpy as np
import pandas as pd

from scanner import swing

TZ = "America/New_York"


def _m5(start, n, f):
    idx = pd.date_range(start, periods=n, freq="5min", tz=TZ)
    x = np.array([f(i, t) for i, t in enumerate(idx)], dtype=float)
    return pd.DataFrame({"open": x, "high": x + 0.5, "low": x - 0.5, "close": x}, index=idx)


def _daily(n=260, base=2000.0, step=1.0):
    idx = pd.date_range(end="2026-12-14", periods=n, freq="B")
    c = base + step * np.arange(n)
    return pd.DataFrame({"open": c, "high": c + 10, "low": c - 10, "close": c}, index=idx)


def test_weekly_breakout_fires_once_on_first_close_above():
    # last week (Sun 6 Dec 17:00 to Fri 11 Dec) flat around 2000, high 2000.5; this week jumps on Tuesday 03:00
    jump = pd.Timestamp("2026-12-15 03:00", tz=TZ)
    df = _m5("2026-11-29 17:00", 6000, lambda i, t: 2010.0 if t >= jump else 2000.0)
    now = pd.Timestamp("2026-12-15 04:05", tz=TZ)
    df = df[df.index + pd.Timedelta(minutes=5) <= now]
    sg = swing.weekly_breakout(df, _daily(), now)
    assert sg and sg["code"] == "A1" and sg["stop"] < sg["entry"]
    assert pd.Timestamp(sg["exit"]) == pd.Timestamp("2026-12-18 15:00", tz=TZ)
    # hours later it's stale: no new signal
    later = pd.Timestamp("2026-12-15 09:05", tz=TZ)
    df2 = _m5("2026-11-29 17:00", 6000, lambda i, t: 2010.0 if t >= jump else 2000.0)
    assert swing.weekly_breakout(df2[df2.index + pd.Timedelta(minutes=5) <= later], _daily(), later) is None


def test_no_breakout_on_thursday():
    now = pd.Timestamp("2026-12-17 04:05", tz=TZ)
    df = _m5("2026-11-29 17:00", 6000, lambda i, t: 2010.0 if t.day == 17 else 2000.0)
    assert swing.weekly_breakout(df[df.index < now], _daily(), now) is None


def test_stop_run_needs_close_back_above():
    idx = pd.date_range("2026-11-02 09:30", "2026-12-15 15:30", freq="1h", tz=TZ)
    idx = idx[(idx.dayofweek < 5) & (idx.hour >= 9) & (idx.hour <= 15)]
    x = pd.Series(600.0, index=idx)
    x[(idx >= pd.Timestamp("2026-12-14 10:00", tz=TZ)) & (idx < pd.Timestamp("2026-12-15 13:00", tz=TZ))] = 598.6
    x[idx >= pd.Timestamp("2026-12-15 13:00", tz=TZ)] = 601.0
    h = pd.DataFrame({"open": x, "high": x + 1, "low": x - 1, "close": x})
    now = pd.Timestamp("2026-12-15 14:05", tz=TZ)
    sg = swing.stop_run("US500", swing.hourly(h, now), now)
    assert sg and sg["code"] == "B" and 0 < sg["extra"]["pct"] < 2
    assert "Close it Friday" in swing.message(sg, now)


def test_check_dedupes_and_respects_hour_gate():
    jump = pd.Timestamp("2026-12-15 03:00", tz=TZ)
    df = _m5("2026-11-29 17:00", 6000, lambda i, t: 2010.0 if t >= jump else 2000.0)
    now = pd.Timestamp("2026-12-15 04:05", tz=TZ)
    df = df[df.index + pd.Timedelta(minutes=5) <= now]
    st, msgs = {}, []
    out = swing.check(st, {"XAUUSD": df}, {"XAUUSD": _daily()}, now, send=lambda m: msgs.append(m) or True)
    assert [s["code"] for s in out] == ["A1"]
    assert swing.check(st, {"XAUUSD": df}, {"XAUUSD": _daily()}, now, send=lambda m: True) == []
    st["swing_hour"] = None
    assert swing.check(st, {"XAUUSD": df}, {"XAUUSD": _daily()}, now, send=lambda m: True) == []
