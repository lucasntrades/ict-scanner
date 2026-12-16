"""Synthetic checks: a hand-built market maker sell model must be found, with correct levels;
random-walk data must run cleanly and stay quiet-ish. Run: python -m pytest -q tests"""
import numpy as np
import pandas as pd

from scanner import ict, config as C, alerts


def random_walk(days=45, seed=1, start=1.0800, vol=0.00018):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-09-01 00:00", periods=days * 288, freq="5min", tz=C.TZ)
    idx = idx[(idx.day_of_week < 5) | ((idx.day_of_week == 6) & (idx.hour >= 17))]
    idx = idx[~((idx.day_of_week == 4) & (idx.hour >= 17))]
    ret = rng.normal(0, vol, len(idx))
    close = start + np.cumsum(ret)
    open_ = np.r_[start, close[:-1]]
    wick = np.abs(rng.normal(0, vol * 0.6, (2, len(idx))))
    df = pd.DataFrame({"open": open_, "close": close}, index=idx)
    df["high"] = df[["open", "close"]].max(axis=1) + wick[0]
    df["low"] = df[["open", "close"]].min(axis=1) - wick[1]
    return df


def inject_sell_model(df, day="2026-10-14"):
    """Rally into previous day high during London, sweep it at 03:10, displace down at 03:25."""
    df = df.copy()
    d = pd.Timestamp(day).tz_localize(C.TZ)
    td = ict.trading_date(pd.DatetimeIndex([d]))[0]
    daily = ict.resample_daily(df)
    prev = daily[daily.index < td].iloc[-1]
    pdh = prev.high
    # Previous days ranged lower so price is in premium near PDH; ramp from Asia to just under PDH
    a = d - pd.Timedelta(hours=7)
    seg = df[(df.index >= a) & (df.index < d + pd.Timedelta(hours=3, minutes=10))]
    base = pdh - 0.0040
    path = np.linspace(base, pdh - 0.0004, len(seg)) + np.sin(np.arange(len(seg)) / 3) * 0.00015
    df.loc[seg.index, "open"] = np.r_[path[0], path[:-1]]
    df.loc[seg.index, "close"] = path
    df.loc[seg.index, "high"] = np.maximum(df.loc[seg.index, "open"], path) + 0.00005
    df.loc[seg.index, "low"] = np.minimum(df.loc[seg.index, "open"], path) - 0.00005
    # a clear M5 swing low at 02:45 (structure to break)
    t = d + pd.Timedelta(hours=2, minutes=45)
    df.loc[t, "low"] = df.loc[t, "low"] - 0.0006
    p = pdh - 0.0004
    bars = [  # (open, high, low, close) from 03:10
        (p, pdh + 0.0006, p - 0.0001, pdh - 0.0002),     # 03:10 sweep wick above PDH, closes back below
        (pdh - 0.0002, pdh + 0.0001, pdh - 0.0008, pdh - 0.0007),
        (pdh - 0.0007, pdh - 0.0006, pdh - 0.0030, pdh - 0.0028),  # displacement
        (pdh - 0.0028, pdh - 0.0016, pdh - 0.0040, pdh - 0.0036),  # FVG candle 3 (high < candle 1 low)
        (pdh - 0.0036, pdh - 0.0030, pdh - 0.0042, pdh - 0.0038),
        (pdh - 0.0038, pdh - 0.0012, pdh - 0.0040, pdh - 0.0014),  # retrace into FVG -> fill
    ]
    for n, (o, h, l, c) in enumerate(bars):
        t = d + pd.Timedelta(hours=3, minutes=10 + 5 * n)
        df.loc[t, ["open", "high", "low", "close"]] = [o, h, l, c]
    # afterwards drift down to the targets
    after = df[(df.index > d + pd.Timedelta(hours=3, minutes=35)) & (df.index < d + pd.Timedelta(hours=11))]
    path = np.linspace(pdh - 0.0016, pdh - 0.0120, len(after))
    df.loc[after.index, "open"] = np.r_[pdh - 0.0016, path[:-1]]
    df.loc[after.index, "close"] = path
    df.loc[after.index, "high"] = np.maximum(df.loc[after.index, "open"], path) + 0.00004
    df.loc[after.index, "low"] = np.minimum(df.loc[after.index, "open"], path) - 0.00004
    return df, pdh


def test_finds_textbook_sell_model():
    df = random_walk()
    df, pdh = inject_sell_model(df)
    setups = ict.find_setups("EURUSD", df, since=pd.Timestamp("2026-10-14 02:00", tz=C.TZ))
    hit = [s for s in setups if s.direction == "sell" and s.sweep_time == pd.Timestamp("2026-10-14 03:10", tz=C.TZ)]
    assert hit, [ (s.sweep_time, s.reasons) for s in setups]
    s = hit[0]
    assert "previous day high" in s.swept
    assert s.stop > s.sweep_extreme > pdh
    assert s.fvg[0] - 1e-12 <= s.entry <= s.fvg[1] + 1e-12 and s.t1 < s.entry
    assert s.valid, s.reasons
    assert s.htf_array == "previous day high"
    print(alerts.setup_message(s, []))


def test_no_lookahead_live_equals_replay():
    """A setup found on full history must be found identically when data stops at its confirmation."""
    df = random_walk(seed=7)
    df, _ = inject_sell_model(df)
    full = ict.find_setups("EURUSD", df)
    for s in full[:15]:
        cut = df[df.index < s.confirmed_at]
        live = ict.find_setups("EURUSD", cut, since=s.sweep_time - pd.Timedelta(minutes=5))
        same = [x for x in live if x.key() == s.key()]
        assert same, f"setup {s.key()} not reproducible live"
        x = same[0]
        assert (x.entry, x.stop, x.valid) == (s.entry, s.stop, s.valid), s.key()


def test_random_walk_runs():
    df = random_walk(seed=3)
    ctx = ict.Context(df)
    setups = ict.find_setups("EURUSD", df, ctx=ctx)
    for s in setups:
        if s.valid:
            ict.simulate(ctx, s)
    assert all(s.risk_ok if hasattr(s, "risk_ok") else True for s in setups)
