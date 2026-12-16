"""Replay history through the scanner: every alert it would have sent, and how each played out.

Usage: python -m scanner.replay EURUSD path/to/EURUSD_M5.csv [--partner GBPUSD path.csv] [--tz NY-close|UTC|...]
MT5 export: View > Symbols > Bars, pick M1 or M5, request range, Export Bars.
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import alerts, data, ict


def run(symbol, df, partner=None, show_all=False, quiet=False):
    ctx = ict.Context(df, symbol=symbol)
    setups = ict.find_setups(symbol, df, partner=partner, ctx=ctx)
    rows = []
    for s in setups:
        if s.valid:
            ict.simulate(ctx, s)
        rows.append(s)
        if not quiet and (s.valid or show_all):
            print(alerts.setup_message(s, []) if s.valid else f"✗ {s.symbol} {s.direction} {s.confirmed_at:%Y-%m-%d %H:%M}: {'; '.join(s.reasons)}")
            if s.valid:
                print(f"→ result: {s.result} ({s.result_r}R)\n")
    valid = [s for s in rows if s.valid]
    traded = [s for s in valid if s.result in ("win", "loss", "time exit")]
    print("=" * 60)
    print(f"{symbol}: {len(rows)} raw sweep+MSS patterns, {len(valid)} passed every playbook rule, {len(traded)} filled")
    if traded:
        r = [s.result_r for s in traded]
        wins = sum(1 for s in traded if s.result == "win")
        print(f"win rate {wins / len(traded):.0%}, total {sum(r):+.1f}R, expectancy {sum(r) / len(r):+.2f}R per trade")
    reasons = pd.Series([x for s in rows if not s.valid for x in s.reasons])
    if len(reasons):
        print("Most common reasons a pattern was rejected:")
        print(reasons.str.replace(r"[\d.]+R", "xR", regex=True).value_counts().head(6).to_string())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("csv")
    ap.add_argument("--partner-csv")
    ap.add_argument("--tz", default="NY-close", help="timezone of the CSV timestamps (MT5 default: NY-close)")
    ap.add_argument("--all", action="store_true", help="also print rejected patterns")
    a = ap.parse_args()
    df = data.load_csv(a.csv, a.tz)
    partner = data.load_csv(a.partner_csv, a.tz) if a.partner_csv else None
    run(a.symbol, df, partner, a.all)


if __name__ == "__main__":
    main()
