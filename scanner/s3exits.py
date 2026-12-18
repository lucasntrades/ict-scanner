"""Round 7: exit variants for S3 gold momentum on 2016-2026 XAUUSD (same entries as live S3).

Entry (unchanged): 08:00 NY, direction of the move since 17:00 the day before, only with the 50-day trend,
initial stop 0.5 x daily ATR (= 1R). Baseline exit: stop or 16:00 NY.

Bars are 5-min. Conservative fills: a stop and a profit level touched in the same bar count as the stop;
a stop moved because of a bar's high/low only takes effect from the next bar.
Costs per trade in price: 0.30 (spread) and 0.50 (spread + commission + slippage), charged on the full position.

Maven check: $5k, 1R = $25 (also $15, $10). Trailing 5% ($250) from the highest equity INCLUDING open profit
(peak taken from each bar's best price before that bar's worst price: pessimistic), 3% daily from the day's
start balance. One account started at the start of every month Feb 2016 - Dec 2025, followed 12 months.
Choosing the best of ~25 variants on the same data flatters the winner: trust only a variant that is
better in BOTH halves (2016-2023 and 2024-2026).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from .lab import Bars, DayCtx, M, stats
from .lab2 import X, _trend
from .widen import load, RECENT


def entries(b, x, dc):
    out = []
    for td in x.by_day:
        tr = _trend(dc, td, "ma50")
        if tr is None:
            continue
        i, j = x.at(td, M("08:00")), x.at(td, M("16:00"))
        if i is None or j is None or j <= i or np.isnan(x.atr_bar[i]):
            continue
        k0 = x.by_day[td].i.iloc[0]
        side = int(np.sign(b.o[i] - b.o[k0]))
        if not side or (tr and side != tr):
            continue
        entry = b.o[i]
        risk = 0.5 * x.atr_bar[i]
        if risk < 1.0:   # MIN_RISK for gold
            continue
        out.append(dict(i=i, j=j, side=side, entry=entry, risk=risk, atr=x.atr_bar[i], td=td))
    return out


def sim(b, t, v, cost):
    """Returns (final R, list of per-bar (best open R, worst open R), exit bar index)."""
    side, e, R, i, j = t["side"], t["entry"], t["risk"], t["i"], t["j"]
    end = j - 1
    if v.get("exit"):
        end = min(end, t["i"] + (v["exit"] - M("08:00")) // 5 - 1)
    stop = e - side * R
    pos, real = 1.0, 0.0
    best = 0.0          # best favourable excursion in R so far
    path = []
    tgt, part, be, trail, trail_after = v.get("tgt"), v.get("part"), v.get("be"), v.get("trail"), v.get("trail_after", 0.0)
    done_part = False
    c = cost / R
    for m in range(i, min(end, len(b.c) - 1) + 1):
        hi = (b.h[m] - e) / R * side if side > 0 else (e - b.l[m]) / R
        lo = (b.l[m] - e) / R * side if side > 0 else (e - b.h[m]) / R
        sR = (stop - e) / R * side
        if lo <= sR:   # stopped (checked first: pessimistic)
            path.append((real + pos * hi, real + pos * sR))
            return real + pos * sR - c, path, m
        fav = hi
        if part and not done_part and hi >= part[0]:
            real += part[1] * part[0]
            pos -= part[1]
            done_part = True
            if v.get("be_after_part"):
                stop = e
        if tgt is not None and hi >= tgt:
            path.append((real + pos * tgt, real + pos * lo))
            return real + pos * tgt - c, path, m
        path.append((real + pos * fav, real + pos * lo))
        best = max(best, hi)
        # stop adjustments take effect from the next bar
        if be is not None and best >= be:
            stop = e if side > 0 and stop < e or side < 0 and stop > e else stop
        if trail is not None and best >= trail_after:
            extreme = e + side * best * R
            ns = extreme - side * trail * t["atr"]
            if (ns - stop) * side > 0:
                stop = ns
    m = min(end, len(b.c) - 1)
    fin = (b.c[m] - e) / R * side
    return real + pos * fin - c, path, m


VARIANTS = {
    "baseline: hold to 16:00": {},
    "exit 12:00": {"exit": M("12:00")},
    "exit 14:00": {"exit": M("14:00")},
    "breakeven at +0.5R": {"be": 0.5},
    "breakeven at +1R": {"be": 1.0},
    "breakeven at +1.5R": {"be": 1.5},
    "target 1R": {"tgt": 1.0},
    "target 1.5R": {"tgt": 1.5},
    "target 2R": {"tgt": 2.0},
    "target 3R": {"tgt": 3.0},
    "half off at +1R, rest to 16:00": {"part": (1.0, 0.5)},
    "half off at +1R, rest breakeven": {"part": (1.0, 0.5), "be_after_part": True},
    "half off at +1.5R, rest breakeven": {"part": (1.5, 0.5), "be_after_part": True},
    "half off at +2R, rest breakeven": {"part": (2.0, 0.5), "be_after_part": True},
    "half off at +1R, rest target 3R": {"part": (1.0, 0.5), "be_after_part": True, "tgt": 3.0},
    "ATR trail 0.5 from start": {"trail": 0.5},
    "ATR trail 0.75 from start": {"trail": 0.75},
    "ATR trail 1.0 from start": {"trail": 1.0},
    "ATR trail 0.5 after +1R": {"trail": 0.5, "trail_after": 1.0},
    "ATR trail 0.75 after +1R": {"trail": 0.75, "trail_after": 1.0},
    "ATR trail 0.25 after +1R": {"trail": 0.25, "trail_after": 1.0},
    "breakeven +1R, ATR trail 0.5 after +2R": {"be": 1.0, "trail": 0.5, "trail_after": 2.0},
    "half off +1R, rest BE + ATR trail 0.5": {"part": (1.0, 0.5), "be_after_part": True, "trail": 0.5, "trail_after": 1.0},
}


def summarize(path):
    """(worst open R, largest in-trade drop from best open R, best open R): enough for the Maven check."""
    a = np.array(path)
    F = np.maximum.accumulate(np.maximum(a[:, 0], 0.0))
    return float(a[:, 1].min()), float((F - a[:, 1]).max()), float(F[-1])


def maven(rows, risk_usd, start, months=12, size=5000.0, trail=250.0, daily=150.0):
    """rows: list of (t, R, (A, D, Fmax)) sorted. Returns (breached, P&L $)."""
    end = start + pd.DateOffset(months=months)
    bal = peak = size
    day, day_start = None, bal
    for t, r, (A, D, Fm) in rows:
        if t < start:
            continue
        if t >= end:
            break
        d = t.tz_convert("UTC").date()
        if d != day:
            day, day_start = d, bal
        if bal + A * risk_usd < peak - trail or D * risk_usd > trail or bal + A * risk_usd < day_start - daily:
            return True, -trail
        peak = max(peak, bal + Fm * risk_usd)
        bal += r * risk_usd
        peak = max(peak, bal)
        if bal < peak - trail:
            return True, -trail
    return False, bal - size


def fixed_lots(b, ents, lots=0.04, cost=0.30):
    """Baseline S3 in dollars at a fixed lot size (1 lot = 100 oz, so 0.04 lots = $4 per $1 move)."""
    usd_per = lots * 100
    rows = []
    for t in ents:
        r, path, _ = sim(b, t, {}, cost)
        u = t["risk"] * usd_per
        rows.append((b.idx[t["i"]], r * u, summarize(path), u))
    pnl = pd.Series([p for _, p, _, _ in rows], index=pd.DatetimeIndex([t for t, _, _, _ in rows]))
    eq = pnl.cumsum()
    dd = (eq.cummax() - eq)
    print(f"=== Baseline S3 at fixed {lots} lots, cost {cost} per trade ===")
    print(f"  total {pnl.sum():+,.0f}$ over {len(pnl)} trades; worst drawdown {dd.max():,.0f}$ (bottom {dd.idxmax():%Y-%m-%d})")
    print(f"  risk per trade: median {np.median([u for *_, u in rows]):.0f}$, smallest {min(u for *_, u in rows):.0f}$, largest {max(u for *_, u in rows):.0f}$")
    y = pnl.groupby(pnl.index.year).agg(["count", "sum"])
    ry = pd.Series([u for *_, u in rows], index=pnl.index).groupby(pnl.index.year).median()
    for yr, q in y.iterrows():
        print(f"  {yr}: {q['sum']:+8,.0f}$ ({int(q['count'])} trades, typical risk {ry[yr]:.0f}$)")
    for y0 in range(2016, 2027):
        bal = peak = 5000.0
        day, ds, hit = None, bal, None
        for t, p, (A, D, Fm), u in rows:
            if t.year < y0:
                continue
            d = t.tz_convert("UTC").date()
            if d != day:
                day, ds = d, bal
            if bal + A * u < peak - 250 or D * u > 250 or bal + A * u < ds - 150 or bal + p < peak - 250:
                hit = t
                break
            peak = max(peak, bal + Fm * u, bal + p)
            bal += p
        print(f"  Maven $5k started Jan {y0}: " + (f"BREACHED {hit:%Y-%m-%d} (balance before {bal:,.0f}$)" if hit else f"never breached, ended {bal - 5000:+,.0f}$"))
    print()


def main():
    df = load("XAUUSD")
    b = Bars(df)
    x, dc = X(b), DayCtx(b)
    ents = entries(b, x, dc)
    print(f"XAUUSD {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}: {len(ents)} S3 entries\n")
    for cost in (0.30, 0.50):
        fixed_lots(b, ents, 0.04, cost)
    if os.environ.get("ONLY_LOTS"):
        return
    starts = pd.date_range("2016-02-01", "2025-12-01", freq="MS", tz=C.TZ)
    summary = []
    for cost in (0.30, 0.50):
        print(f"=== cost {cost:.2f} per trade ===")
        for name, v in VARIANTS.items():
            rows = []
            for t in ents:
                r, path, _ = sim(b, t, v, cost)
                rows.append((b.idx[t["i"]], r, summarize(path)))
            rs = [r for _, r, _ in rows]
            st = stats(rs)
            old = stats([r for t, r, _ in rows if t < RECENT])
            new = stats([r for t, r, _ in rows if t >= RECENT])
            yr = pd.Series(rs, index=pd.DatetimeIndex([t for t, _, _ in rows])).groupby(lambda t: t.year).sum()
            win = np.mean([r > 0 for r in rs])
            mv = {}
            for usd in (25, 15, 10):
                res = [maven(rows, usd, s) for s in starts]
                mv[usd] = (np.mean([br for br, _ in res]), np.mean([p for _, p in res]))
            print(f"{name:42s} n={st['n']} win={win:.0%} R/tr={st['r']:+.3f} tot={st['tot']:+.0f} DD={st['dd']:.0f} "
                  f"| 16-23 {old['r']:+.3f} 24-26 {new['r']:+.3f} | yrs+ {(yr > 0).sum()}/{len(yr)} "
                  f"| Maven 12m breach/avg$: $25 {mv[25][0]:.0%}/{mv[25][1]:+.0f} $15 {mv[15][0]:.0%}/{mv[15][1]:+.0f} "
                  f"$10 {mv[10][0]:.0%}/{mv[10][1]:+.0f}")
            summary.append(dict(cost=cost, name=name, n=st["n"], win=win, r=st["r"], tot=st["tot"], dd=st["dd"],
                                old=old["r"], new=new["r"], ypos=int((yr > 0).sum()),
                                br25=mv[25][0], pnl25=mv[25][1], br15=mv[15][0], pnl15=mv[15][1], br10=mv[10][0], pnl10=mv[10][1]))
        print()
    s = pd.DataFrame(summary)
    base = s[s.name.str.startswith("baseline")].set_index("cost")
    s["both_halves_better"] = s.apply(lambda q: q.old > base.loc[q.cost, "old"] and q.new > base.loc[q.cost, "new"], axis=1)
    print("Variants better than baseline in BOTH halves (cost 0.30 / 0.50):")
    for name in VARIANTS:
        f = s[s.name == name]
        print(f"  {name:42s} {' / '.join('yes' if q else 'no' for q in f.both_halves_better)}")
    os.makedirs("results", exist_ok=True)
    s.to_csv("results/s3_exits.csv", index=False)


if __name__ == "__main__":
    main()
