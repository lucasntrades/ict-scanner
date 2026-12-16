"""Print what the scanner sees today (all grades, sweeps), without sending anything."""
import pandas as pd

from . import config as C, data, ict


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


if __name__ == "__main__":
    main()
