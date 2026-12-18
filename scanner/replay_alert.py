"""Replay today's graded setups on one market against 1-minute prices (how late was the alert, did the entry fill?)."""
from __future__ import annotations

import os
import time

import pandas as pd

from . import config as C, data, ict

SYM = os.environ.get("SYM", "XAUUSD")


def main():
    now = pd.Timestamp.now(tz=C.TZ)
    df = data.drop_open_bar(data.twelvedata(SYM), now)
    p = C.SYMBOLS[SYM]["smt"]
    partner = data.drop_open_bar(data.twelvedata(p), now) if p else None
    time.sleep(10)
    m1 = data.twelvedata(SYM, "1min", 400)
    ctx = ict.Context(df, symbol=SYM)
    print(f"now {now:%H:%M} NY")
    for s in ict.find_setups(SYM, df, partner=partner, since=now.normalize(), ctx=ctx):
        if s.grade not in ("A+", "A"):
            continue
        print(f"\n{s.grade} {s.direction} {s.model}: sweep {s.sweep_time:%H:%M} extreme {s.sweep_extreme}, "
              f"MSS {s.mss_time:%H:%M}, confirmed bar {s.confirmed_at:%H:%M} (closes {s.confirmed_at + pd.Timedelta(minutes=5):%H:%M})")
        print(f"  entry {s.entry:.2f} FVG {s.fvg[0]:.2f}-{s.fvg[1]:.2f} stop {s.stop:.2f} t1 {s.t1} ({s.t1_name}) rr {s.rr}")
        side = -1 if s.direction == "sell" else 1
        w = m1[(m1.index >= s.sweep_time) & (m1.index <= s.confirmed_at + pd.Timedelta(minutes=75))]
        for t, b in w.iterrows():
            flag = ""
            if t >= s.confirmed_at + pd.Timedelta(minutes=5):
                if (side < 0 and b.high >= s.entry) or (side > 0 and b.low <= s.entry):
                    flag += " <-- entry touched"
                if (side < 0 and b.high >= s.stop) or (side > 0 and b.low <= s.stop):
                    flag += " <-- STOP"
                if s.t1 and ((side < 0 and b.low <= s.t1) or (side > 0 and b.high >= s.t1)):
                    flag += " <-- T1"
            print(f"  {t:%H:%M} O {b.open:.2f} H {b.high:.2f} L {b.low:.2f} C {b.close:.2f}{flag}")


if __name__ == "__main__":
    main()
