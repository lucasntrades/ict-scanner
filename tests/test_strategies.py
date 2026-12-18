import numpy as np
import pandas as pd

from scanner import strategies


def _frame(trend=-1.0):
    idx = pd.date_range("2026-10-01 18:00", "2026-12-16 08:55", freq="5min", tz="America/New_York")
    idx = idx[idx.dayofweek < 5]
    rng = np.random.default_rng(1)
    c = 3700 + np.cumsum(rng.normal(trend * 0.02, 1.0, len(idx)))
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame(dict(open=o, high=np.maximum(o, c) + 0.5, low=np.minimum(o, c) - 0.5, close=c), index=idx)
    # today: steady fall from the 17:00 open, then a $25 drop at 08:00-08:15
    today = df.index >= pd.Timestamp("2026-12-15 17:00", tz="America/New_York")
    df.loc[today, ["open", "high", "low", "close"]] -= np.linspace(0, 30, today.sum())[:, None]
    late = df.index >= pd.Timestamp("2026-12-16 08:00", tz="America/New_York")
    df.loc[late, ["open", "high", "low", "close"]] -= np.linspace(0, 25, late.sum())[:, None]
    daily = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    daily.index = daily.index.tz_localize(None)
    return df, daily


def test_s3_fires_on_down_day_and_tracks():
    df, daily = _frame()
    daily = pd.concat([daily.iloc[:1].assign(close=4000.0)] * 60 + [daily])  # long history above: MA50 says down
    daily.index = pd.date_range(end=daily.index[-1], periods=len(daily), freq="D")
    now = pd.Timestamp("2026-12-16 09:00", tz="America/New_York")
    sigs = strategies.check("XAUUSD", df, daily, now)
    s3 = [s for s in sigs if s["code"] == "S3"]
    assert s3 and s3[0]["side"] == -1 and s3[0]["stop"] > s3[0]["entry"]
    assert "PAPER" in strategies.message(s3[0])
    assert strategies.outcome(s3[0], df, now) is None  # still open before 16:00


def test_gold_core_tag_and_no_fx_impulse():
    sig = dict(code="S3", symbol="XAUUSD", side=-1, entry=3700.0, stop=3705.0, target=None,
               time="2026-12-16 08:00-05:00", exit="2026-12-16 16:00-05:00", why="test")
    assert "GOLD CORE" in strategies.message(sig)
    fx = dict(sig, code="S1", symbol="GBPUSD", entry=1.27, stop=1.268)
    assert "WATCH ONLY" in strategies.message(fx)
    df, daily = _frame()
    now = pd.Timestamp("2026-12-16 09:00", tz="America/New_York")
    assert not [s for s in strategies.check("EURUSD", df / 2000, daily / 2000, now) if s["code"] == "S4"]


def _daily(n, calm_last14):
    idx = pd.date_range(end="2026-12-17", periods=n, freq="D")
    rng = [30.0] * (n - 14) + [10.0 if calm_last14 else 60.0] * 14
    close = 4000 - np.arange(n) * 2.0   # falling: below MA50
    return pd.DataFrame({"open": close, "high": close + np.array(rng) / 2, "low": close - np.array(rng) / 2, "close": close}, index=idx)


def test_s3_calm_filter_and_breakeven():
    df, _ = _frame()
    now = pd.Timestamp("2026-12-16 09:00", tz="America/New_York")
    calm = [s for s in strategies.check("XAUUSD", df, _daily(150, True), now) if s["code"] == "S3"]
    wild = [s for s in strategies.check("XAUUSD", df, _daily(150, False), now) if s["code"] == "S3"]
    short = [s for s in strategies.check("XAUUSD", df, _daily(90, True), now) if s["code"] == "S3"]
    assert calm and not wild and not short
    sg = calm[0]
    assert sg["be"] == 1.0 and "breakeven" in strategies.message(sg)
    # price falls 1R (breakeven armed) then rallies back to entry: result 0R, not -1R
    e, risk = sg["entry"], sg["stop"] - sg["entry"]
    t0 = pd.Timestamp(sg["time"])
    idx = pd.date_range(t0, periods=3, freq="5min")
    path = pd.DataFrame({"open": [e, e - risk, e], "high": [e, e - risk * 0.5, e + 1],
                         "low": [e - 1, e - risk * 1.1, e - risk * 0.5], "close": [e - 1, e - risk, e + 1]}, index=idx)
    assert strategies.outcome(sg, path, t0 + pd.Timedelta(hours=1))[1] == 0.0
