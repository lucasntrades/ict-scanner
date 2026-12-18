"""Dry run of the swing alerts on live Twelve Data (prints, never sends). report.yml module=swing_dry"""
import pandas as pd

from . import config as C, data, swing

now = pd.Timestamp.now(tz=C.TZ)
gold = data.drop_open_bar(data.twelvedata("XAUUSD"), now)
daily = data.twelvedata("XAUUSD", "1day", 150)
daily.index = daily.index.tz_localize(None).normalize()
print(f"now {now}, gold 5m {gold.index[0]} .. {gold.index[-1]}, daily {daily.index[0].date()} .. {daily.index[-1].date()}")
d = daily[daily.index < now.tz_localize(None).normalize()]
print(f"gold ATR20 {swing.atr20(d):.2f}, RSI2 {swing.rsi2(d.close.tail(3)):.0f}, close {d.close.iloc[-1]:.2f}, "
      f"20d high {d.high.iloc[-21:-1].max():.2f}, SMA100 {d.close.tail(100).mean():.2f}")
wk = swing.week_id(gold.index)
cur = swing.week_id(pd.DatetimeIndex([now]))[0]
print(f"gold last week high {gold[wk == cur - 1].high.max():.2f}, this week high {gold[wk == cur].high.max():.2f}")
for td in ("SPY", "QQQ"):
    h = swing.hourly(data.twelvedata_td(td, "1h", 400), now)
    w = swing.week_id(h.index)
    print(f"{td}: {h.index[0]} .. {h.index[-1]} ({len(h)} bars), last week low {h[w == cur - 1].low.min():.2f}, "
          f"this week low {h[w == cur].low.min():.2f}, ATR20 {swing.atr20(h.groupby(h.index.date).agg({'open':'first','high':'max','low':'min','close':'last'}).iloc[:-1]):.2f}")
st = {}
out = swing.check(st, {"XAUUSD": gold}, {"XAUUSD": daily}, now, fetch=lambda td: data.twelvedata_td(td, "1h", 400),
                  send=lambda m: print("---- WOULD SEND ----\n" + m) or True)
print("signals:", [s["key"] for s in out])
# Replay the last 3 weeks hour by hour on gold to show what A1 would have sent
for t in pd.date_range(now - pd.Timedelta(days=21), now, freq="1h"):
    sg = swing.weekly_breakout(gold[gold.index + pd.Timedelta(minutes=5) <= t], daily, t)
    if sg:
        print(f"replay A1 at {t}: entry {sg['entry']:.2f} stop {sg['stop']:.2f} ({sg['why']})")
