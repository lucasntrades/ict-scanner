"""Print every trade the bot recommended (sent to Telegram) with its outcome, one JSON line each,
for Claude to copy into Lucas's journal Sheet. Reads the cached bot state (state/state.json)."""
from __future__ import annotations

import json

import pandas as pd

from . import config as C
from .run import load_state

MELB = "Australia/Melbourne"


def rows(st):
    out = []
    for a in st.get("alerts", []):
        if a.get("grade") not in ("A+", "A"):
            continue
        t = pd.Timestamp(a["confirmed_at"])
        out.append(dict(id=a["key"], melbourne=t.tz_convert(MELB).strftime("%Y-%m-%d %H:%M"), ny=t.strftime("%Y-%m-%d %H:%M"),
                        market=a["symbol"], side=a["direction"], source=f"ICT {a['grade']} ({a.get('model', '')})",
                        entry=a["entry"], stop=a["stop"], target=a.get("t1"), result=a.get("result") or "pending",
                        r=a.get("result_r")))
    for p in st.get("paper", []):
        if p.get("late") or p.get("silent"):
            continue
        t = pd.Timestamp(p["time"])
        src = "Your zone (reversal)" if p["code"] == "ZONE" else f"{p['code']} tested strategy (paper)"
        out.append(dict(id=p["key"], melbourne=t.tz_convert(MELB).strftime("%Y-%m-%d %H:%M"), ny=t.strftime("%Y-%m-%d %H:%M"),
                        market=p["symbol"], side="buy" if p["side"] > 0 else "sell", source=src,
                        entry=p["entry"], stop=p["stop"], target=p.get("target"), result=p.get("result") or "open",
                        r=p.get("result_r")))
    return sorted(out, key=lambda r: r["ny"])


def main():
    st = load_state()
    rs = rows(st)
    print(f"JOURNAL_BEGIN {len(rs)} trades")
    for r in rs:
        print("JOURNAL " + json.dumps(r, default=float))
    print("JOURNAL_END")


if __name__ == "__main__":
    main()
