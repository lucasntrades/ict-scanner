"""Backtest the scanner on recent Twelve Data history (runs on GitHub, see backtest.yml).

Fetches up to PAGES x 5000 M5 bars per market, replays every setup the scanner would have
found, simulates each one (limit fill, stop or target 1, close by 11:30 NY) and prints
results by grade, model and confluence. No news filter (no news history), no spread or slippage.
"""
from __future__ import annotations

import os
import sys
import time

import pandas as pd

from . import config as C, data, ict


def history(symbol, pages):
    frames, end = [], None
    for _ in range(pages):
        import urllib.parse
        q = {"symbol": C.SYMBOLS[symbol]["td"], "interval": "5min", "outputsize": 5000,
             "timezone": C.TZ, "order": "ASC", "apikey": os.environ["TWELVEDATA_API_KEY"]}
        if end is not None:
            q["end_date"] = (end - pd.Timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
        d = data._get(f"{data.TD_URL}?{urllib.parse.urlencode(q)}")
        time.sleep(8)  # free tier: 8 calls a minute
        if d.get("status") != "ok":
            print(f"{symbol}: {d.get('message')}")
            break
        df = pd.DataFrame(d["values"])
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("datetime"))).tz_localize(C.TZ, ambiguous="NaT", nonexistent="shift_forward")
        df = df[df.index.notna()][["open", "high", "low", "close"]].astype(float)
        frames.append(df)
        print(f"{symbol}: page {len(frames)} {len(df)} bars from {df.index.min()}", flush=True)
        end = df.index.min()
        if len(df) < 5000:
            break
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()]


SPREAD = {"EURUSD": 0.00008, "GBPUSD": 0.00012, "XAUUSD": 0.30}  # typical round-trip cost


def net_r(s):
    return s.result_r - SPREAD[s.symbol] / abs(s.stop - s.entry)


def stats(rows, label):
    done = [s for s in rows if s.result in ("win", "loss", "time exit")]
    if not rows:
        return f"| {label} | 0 | | | | |"
    if not done:
        return f"| {label} | {len(rows)} | 0 | | | |"
    r = [net_r(s) for s in done]
    wins = sum(1 for s in done if s.result == "win")
    return f"| {label} | {len(rows)} | {len(done)} | {wins / len(done):.0%} | {sum(r):+.1f} | {sum(r) / len(r):+.2f} |"


def main():
    pages = int(os.environ.get("PAGES", "6"))
    if os.environ.get("SOURCE", "twelvedata") == "dukascopy":
        from . import dukascopy
        days = int(os.environ.get("DAYS", "400"))
        frames = {s: dukascopy.history(s, days) for s in C.SYMBOLS}
    else:
        frames = {s: history(s, pages) for s in C.SYMBOLS}
    out = []
    allrows = []
    for sym, df in frames.items():
        print(f"{sym}: {len(df)} bars {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}", flush=True)
        t0 = time.time()
        ctx = ict.Context(df, symbol=sym)
        p = C.SYMBOLS[sym]["smt"]
        setups = ict.find_setups(sym, df, partner=frames.get(p) if p else None, ctx=ctx)
        for s in setups:
            ict.simulate(ctx, s)
            s._ctx = ctx
        allrows += setups
        print(f"{sym}: {len(setups)} setups in {time.time() - t0:.0f}s", flush=True)
    print("R figures are after spread (EURUSD 0.8 pip, GBPUSD 1.2 pips, gold $0.30).")
    hdr = ["| Group | Setups | Filled | Win rate | Total R | R per trade |", "|---|---|---|---|---|---|"]
    out.append("## By grade\n" + "\n".join(hdr))
    for g in ("A+", "A", "B", "Risky", "Skip"):
        out.append(stats([s for s in allrows if s.grade == g], g))
    out.append(stats([s for s in allrows if s.grade in ("A+", "A")], "A+ and A (alerted)"))
    out.append("\n## Alerted (A+/A) by market and model\n" + "\n".join(hdr))
    alerted = [s for s in allrows if s.grade in ("A+", "A")]
    for sym in C.SYMBOLS:
        out.append(stats([s for s in alerted if s.symbol == sym], sym))
    for m in sorted({s.model for s in allrows}):
        out.append(stats([s for s in alerted if s.model == m], m))
    for kz in ("London", "NY AM"):
        out.append(stats([s for s in alerted if s.killzone == kz], kz))
    out.append("\n## Alerted (A+/A) by quarter, and A+ only\n" + "\n".join(hdr))
    for q in sorted({str(s.confirmed_at.to_period("Q")) for s in allrows}):
        out.append(stats([s for s in alerted if str(s.confirmed_at.to_period("Q")) == q], f"A+/A {q}"))
    for g in ("A+", "A", "B"):
        for sym in C.SYMBOLS:
            out.append(stats([s for s in allrows if s.grade == g and s.symbol == sym], f"{g} {sym}"))
    out.append("\n## Every setup with all hard rules passed (A+, A, B), by confluence\n" + "\n".join(hdr))
    passed = [s for s in allrows if s.grade in ("A+", "A", "B")]
    for cf in sorted({c.split(" (")[0] if c.startswith("entry") else c for s in allrows for c in s.confluences}):
        out.append(stats([s for s in passed if any(c.startswith(cf) for c in s.confluences)], f"with {cf}"))
        out.append(stats([s for s in passed if not any(c.startswith(cf) for c in s.confluences)], f"without {cf}"))
    for n in range(0, 7):
        out.append(stats([s for s in passed if s.score == n], f"score {n}"))
    out.append("\n## Setups that broke exactly one rule, by rule\n" + "\n".join(hdr))
    one = [s for s in allrows if len(s.reasons) == 1]
    for r in sorted({s.reasons[0].split(" only")[0].split(":")[0] for s in one}):
        out.append(stats([s for s in one if s.reasons[0].startswith(r)], r[:60]))
    out.append("\n## Rules that knocked setups out (Risky + Skip)\n")
    rs = pd.Series([r.split(" only")[0].split(":")[0] for s in allrows if s.grade in ("Risky", "Skip") for r in s.reasons])
    out.append(rs.value_counts().head(10).to_string() if len(rs) else "none")
    out.append("\n## Alerted setups\n| When (NY) | Market | Side | Model | Grade | R:R | Result | Confluences |\n|---|---|---|---|---|---|---|---|")
    for s in sorted(alerted, key=lambda s: s.confirmed_at):
        out.append(f"| {s.confirmed_at:%Y-%m-%d %H:%M} | {s.symbol} | {s.direction} | {s.model} | {s.grade} | {s.rr:.1f} | {s.result} {s.result_r} | {', '.join(s.confluences)} |")
    out.append("\n## Entry and expiry variants (A+/A only, and all setups passing hard rules)\n" + "\n".join(hdr))
    import copy
    for mode in ("far", "ce", "near"):
        for exp in (30, 60, 120):
            for label, group in (("A+/A", alerted), ("A+/A/B", passed)):
                res = []
                for s in group:
                    v = copy.copy(s)
                    lo, hi = v.fvg
                    sell = v.direction == "sell"
                    v.entry = {"far": hi if sell else lo, "near": lo if sell else hi, "ce": (lo + hi) / 2}[mode]
                    risk = abs(v.stop - v.entry)
                    if v.t1 is None or risk <= 0:
                        continue
                    v.rr = abs(v.entry - v.t1) / risk
                    ict.simulate(s._ctx, v, exp)
                    res.append(v)
                out.append(stats(res, f"{label} entry {mode}, expiry {exp}m"))
    out.append("\n## Catch-the-first-move variants: sell/buy at market when the setup confirms (no waiting for a retrace)\n" + "\n".join(hdr))
    for label, group in (("A+/A", alerted), ("A+/A/B", passed)):
        for tgt in ("t1", "2R", "3R"):
            res = []
            for s in group:
                v = copy.copy(s)
                c = s._ctx
                p = c.pos(v.confirmed_at)
                if p + 1 >= len(c.c):
                    continue
                v.entry = float(c.o[p + 1])
                risk = (v.stop - v.entry) if v.direction == "sell" else (v.entry - v.stop)
                if risk <= 0:
                    continue
                if tgt == "t1":
                    if v.t1 is None or (v.entry - v.t1) * (1 if v.direction == "sell" else -1) <= 0:
                        continue
                else:
                    k = float(tgt[0])
                    v.t1 = v.entry - k * risk if v.direction == "sell" else v.entry + k * risk
                v.rr = abs(v.entry - v.t1) / risk
                v.confirmed_at = c.idx[p + 1]
                ict.simulate(c, v, 10)
                res.append(v)
            out.append(stats(res, f"{label} market entry, target {tgt}"))
    text = "\n".join(out)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(text + "\n")
    for s in allrows:
        del s._ctx
    rows = pd.DataFrame([s.as_dict() for s in allrows])
    os.makedirs("results", exist_ok=True)
    rows.to_csv("results/backtest_setups.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
