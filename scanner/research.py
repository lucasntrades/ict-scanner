"""Variant research with a train/test split (runs on GitHub with cached Dukascopy data).

Finds every sweep/MSS/FVG pattern once, then replays each one under many entry/stop/target/filter
choices. Variants are ranked on the TRAIN months only; the TEST months show whether that holds up.
All R figures are after spread.
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from . import config as C, ict

SPLIT = pd.Timestamp(os.environ.get("SPLIT", "2026-07-01"), tz=C.TZ)
SPREAD = {"EURUSD": 0.00008, "GBPUSD": 0.00012, "XAUUSD": 0.30}
BIAS_WORDS = ("draw", "premium", "discount", "higher-timeframe")


def sim(ctx, s, entry, stop, target, expiry_min=60):
    sell = s.direction == "sell"
    p = ctx.pos(s.confirmed_at)
    expiry = s.confirmed_at + pd.Timedelta(minutes=expiry_min)
    day_end = s.confirmed_at.normalize() + pd.Timedelta(hours=11, minutes=30)
    if s.confirmed_at >= day_end:
        day_end += pd.Timedelta(days=1)
    risk = abs(stop - entry)
    h, l, c, o, idx = ctx.h, ctx.l, ctx.c, ctx.o, ctx.idx
    filled = False
    for m in range(p, len(c)):
        t = idx[m]
        if not filled:
            if t >= expiry:
                return None
            if (c[m] > s.sweep_extreme) if sell else (c[m] < s.sweep_extreme):
                return None
            if (h[m] >= entry) if sell else (l[m] <= entry):
                filled = True
            else:
                continue
        if t >= day_end:
            r = ((entry - o[m]) if sell else (o[m] - entry)) / risk
            break
        if (h[m] >= stop) if sell else (l[m] <= stop):
            r = -1.0
            break
        if (l[m] <= target) if sell else (h[m] >= target):
            r = abs(target - entry) / risk
            break
    else:
        return None
    return r - SPREAD[s.symbol] / risk


def main():
    from . import dukascopy
    days = int(os.environ.get("DAYS", "400"))
    frames = {s: dukascopy.history(s, days) for s in C.SYMBOLS}
    rows = []
    for sym, df in frames.items():
        t0 = time.time()
        ctx = ict.Context(df, symbol=sym)
        p = C.SYMBOLS[sym]["smt"]
        for s in ict.find_setups(sym, df, partner=frames.get(p) if p else None, ctx=ctx):
            rows.append((ctx, s))
        print(f"{sym}: patterns found in {time.time() - t0:.0f}s", flush=True)

    filters = {
        "every pattern": lambda s: True,
        "killzone only": lambda s: s.killzone in ("London", "NY AM"),
        "killzone + bias rules pass": lambda s: s.killzone in ("London", "NY AM") and not any(r.startswith(BIAS_WORDS) or "premium" in r or "discount" in r or "draw" in r for r in s.reasons),
        "killzone + bias rules FAIL": lambda s: s.killzone in ("London", "NY AM") and any("premium" in r or "discount" in r or "draw" in r for r in s.reasons),
        "all hard rules pass (A+/A/B)": lambda s: s.grade in ("A+", "A", "B"),
        "A+/A": lambda s: s.grade in ("A+", "A"),
        "killzone, Silver Bullet model": lambda s: s.killzone in ("London", "NY AM") and s.model == "Silver Bullet",
        "killzone, market maker model": lambda s: s.killzone in ("London", "NY AM") and s.model != "Silver Bullet",
        "London only": lambda s: s.killzone == "London",
        "NY AM only": lambda s: s.killzone == "NY AM",
        "killzone + strong displacement": lambda s: s.killzone in ("London", "NY AM") and "strong displacement" in s.confluences,
        "killzone + Unicorn": lambda s: s.killzone in ("London", "NY AM") and any(c.startswith("Unicorn") for c in s.confluences),
        "killzone + midnight open right side": lambda s: s.killzone in ("London", "NY AM") and any(c.startswith("entry") for c in s.confluences),
    }
    entries = ("near", "ce", "far")
    stops = (1.0, 1.5, 2.0)            # stop distance as a multiple of entry-to-sweep distance
    targets = ("liq", 1.0, 1.5, 2.0, 3.0)
    results = []
    for (fname, f), en, sm, tg in itertools.product(filters.items(), entries, stops, targets):
        if f is None:
            continue
        tr, te = [], []
        for ctx, s in rows:
            if not f(s):
                continue
            sell = s.direction == "sell"
            lo, hi = s.fvg
            entry = {"near": lo if sell else hi, "far": hi if sell else lo, "ce": (lo + hi) / 2}[en]
            base = (s.stop - entry) if sell else (entry - s.stop)
            if base <= 0:
                continue
            stop = entry + sm * base if sell else entry - sm * base
            risk = sm * base
            if tg == "liq":
                if s.t1 is None:
                    continue
                target = s.t1
                if abs(entry - target) / risk < 1.0:
                    continue
            else:
                target = entry - tg * risk if sell else entry + tg * risk
            r = sim(ctx, s, entry, stop, target)
            if r is None:
                continue
            (tr if s.confirmed_at < SPLIT else te).append(r)
        results.append(dict(filter=fname, entry=en, stop=sm, target=tg,
                            n_train=len(tr), r_train=np.mean(tr) if tr else np.nan, tot_train=sum(tr),
                            n_test=len(te), r_test=np.mean(te) if te else np.nan, tot_test=sum(te)))
    res = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    res.to_csv("results/research.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    fmt = lambda d: d.round(3).to_string(index=False)
    print(f"\nTrain before {SPLIT:%Y-%m-%d}, test after. R per trade after spread.")
    print("\n## Top 25 variants by TRAIN R/trade (min 60 train trades)")
    good = res[res.n_train >= 60].sort_values("r_train", ascending=False)
    print(fmt(good.head(25)))
    print("\n## Best variant per filter (by train)")
    print(fmt(good.groupby("filter").head(1)))
    print("\n## How many variants were positive in train AND test")
    both = good[(good.r_train > 0) & (good.r_test > 0) & (good.n_test >= 30)]
    print(f"{len(both)} of {len(good)}")
    print(fmt(both.sort_values("r_test", ascending=False).head(15)))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write("```\n" + fmt(good.head(25)) + "\n```\n")


if __name__ == "__main__":
    main()
