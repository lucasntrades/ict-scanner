"""Print what the scanner sees today (all grades, sweeps), without sending anything."""
import pandas as pd

from . import config as C, data, ict, strategies


def main():
    now = pd.Timestamp.now(tz=C.TZ)
    frames = {s: data.drop_open_bar(data.twelvedata(s, outputsize=2000), now) for s in C.SYMBOLS}
    since = now.normalize()
    for sym, df in frames.items():
        ctx = ict.Context(df, symbol=sym)
        p = C.SYMBOLS[sym]["smt"]
        print(f"\n{sym} last {df.close.iloc[-1]} at {df.index[-1]:%H:%M} NY")
        for s in ict.find_setups(sym, df, partner=frames.get(p) if p else None, since=since, ctx=ctx):
            print(f"  {s.confirmed_at:%H:%M} {s.grade:5} {s.direction:4} {s.model} rr={s.rr and round(s.rr,1)} "
                  f"conf={len(s.confluences)} fails={'; '.join(s.reasons)}")
        for w in ict.recent_sweeps(sym, ctx, len(df), bars=72, major_only=False):
            print(f"  sweep {w['time']:%H:%M} {w['direction']} {', '.join(w['swept'])}")
        try:
            import time; time.sleep(25)  # free tier: 8 calls a minute
            d = data.twelvedata(sym, "1day", 150)
            d.index = d.index.tz_localize(None).normalize()
            full = data.drop_open_bar(data.twelvedata(sym), now)
            _o = full[full.index >= pd.Timestamp(f"{ict.trading_date(pd.DatetimeIndex([now]))[0].date()} 17:00", tz=C.TZ) - pd.Timedelta(days=1)]
            if len(_o):
                print(f"  17:00 NY open {_o.open.iloc[0]:.5g}, day low so far {_o.low.min():.5g} at {_o.low.idxmin():%H:%M}")
            print("  strategy context:", strategies.context(full, d, ict.trading_date(pd.DatetimeIndex([now]))[0]))
            for sg in strategies.check(sym, full, d, now):
                print(f"  PAPER {sg['code']} {'buy' if sg['side'] > 0 else 'sell'} {sg['time'][11:16]} entry {sg['entry']:.5g} "
                      f"stop {sg['stop']:.5g} target {sg['target']} -> {strategies.outcome(sg, full, now)} | {sg['why']}")
        except Exception as e:
            print("  strategy check failed:", e)


if __name__ == "__main__":
    main()
