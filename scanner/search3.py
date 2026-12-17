"""Round 8: overnight search for something better than S3, on 2016-2026 data for 8 markets.

Honest periods (fixed before the run, 17 Dec 2026):
  TRAIN  2016-01-01 .. 2020-12-31   everything is chosen here, and only here
  HOLD   2021-01-01 .. 2023-12-09   never used by any earlier round; judged once, no re-choosing
  SEEN   2023-12-10 ..              earlier rounds chose S1-S4 on this; shown for information only
Costs: 1.5 x the lab spreads (spread + commission + slippage).

Steps
  grid   (MODE=grid, SYMBOL, PART=lab|lab2|impulse): every variant of every family on one market -> trades file
  select (MODE=select): pick on TRAIN, judge on HOLD; S3 regime filters; portfolio of S3 + picks; Maven check.
"""
from __future__ import annotations

import itertools
import os
import glob
import time

import numpy as np
import pandas as pd

from . import config as C
from . import lab, lab2, impulse
from .lab import Bars, DayCtx, M, stats, daily_from, atr
from .lab2 import X
from .widen import load  # also registers the new pairs' costs

COST_X = 1.5
for k in list(lab.SPREAD):
    lab.SPREAD[k] *= COST_X

TRAIN_END = pd.Timestamp("2021-01-01", tz=C.TZ)
HOLD_END = pd.Timestamp("2023-12-10", tz=C.TZ)
PARTNER = {"EURUSD": "GBPUSD", "GBPUSD": "EURUSD"}


def period(t):
    return "train" if t < TRAIN_END else "hold" if t < HOLD_END else "seen"


def _ts(t):
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize(C.TZ)
    return int(t.tz_convert("UTC").value // 10**9)


def grid_variants(part, sym):
    if part == "lab":
        for fam, prm in lab.variants():
            yield f"lab|{lab.label(fam, prm)}", ("lab", fam, prm)
    elif part == "lab2":
        for fam, prm in lab2.variants():
            if fam == "smt" and sym not in PARTNER:
                continue
            yield f"lab2|{lab2.name_of(fam, prm)}", ("lab2", fam, prm)
    else:
        for wname, k, th, brk in itertools.product(impulse.WINDOWS, impulse.KS, impulse.THS, impulse.BRKS):
            for trend, entry, tgt in itertools.product(impulse.TRENDS, impulse.ENTRIES, impulse.TGTS):
                yield (f"imp|{wname} k={k} th={th} brk={brk} trend={trend} entry={entry} tgt={tgt}",
                       ("imp", (wname, k, th, brk), (trend, entry, tgt)))


def grid(sym, part):
    syms = [sym] + ([PARTNER[sym]] if part == "lab2" and sym in PARTNER else [])
    bars = {s: Bars(load(s)) for s in syms}
    xs = {s: X(b) for s, b in bars.items()}
    dcs = {s: DayCtx(b) for s, b in bars.items()}
    b, x, dc = bars[sym], xs[sym], dcs[sym]
    rows, names = [], []
    t0 = time.time()
    sig_cache = {}
    vs = list(grid_variants(part, sym))
    if os.environ.get("LIMIT"):
        vs = vs[:: max(1, len(vs) // int(os.environ["LIMIT"]))]
    print(f"{sym} {part}: {len(vs)} variants", flush=True)
    for vid, (name, spec) in enumerate(vs):
        try:
            if spec[0] == "lab":
                tr = lab.run_variant(spec[1], spec[2], b, dc, sym)
            elif spec[0] == "lab2":
                tr = lab2.run_variant(spec[1], spec[2], bars, xs, dcs, sym)
            else:
                (wname, k, th, brk), (trend, entry, tgt) = spec[1], spec[2]
                key = (wname, k, th, brk)
                if key not in sig_cache:
                    sig_cache = {key: impulse.signals(b, x, k, th, impulse.WINDOWS[wname], brk)}
                tr = impulse.run(b, dc, sym, sig_cache[key], trend, entry, tgt)
        except Exception as e:
            print(f"error {name}: {e}", flush=True)
            continue
        names.append((vid, name))
        rows += [(vid, _ts(t), round(float(r), 4)) for t, r in tr if r is not None and np.isfinite(r)]
        if vid % 100 == 0:
            print(f"  {vid}/{len(vs)} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs("grid", exist_ok=True)
    pd.DataFrame(rows, columns=["vid", "t", "r"]).to_csv(f"grid/{sym}_{part}_trades.csv.gz", index=False)
    pd.DataFrame(names, columns=["vid", "name"]).to_csv(f"grid/{sym}_{part}_names.csv", index=False)
    print(f"{sym} {part}: {len(rows)} trades, {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- selection

def load_grid():
    out = {}
    for f in glob.glob("grid/**/*_names.csv", recursive=True):
        base = os.path.basename(f)[: -len("_names.csv")]
        sym, part = base.split("_")
        names = pd.read_csv(f).set_index("vid").name
        tr = pd.read_csv(f.replace("_names.csv", "_trades.csv.gz"))
        tr["t"] = pd.to_datetime(tr.t, unit="s", utc=True).dt.tz_convert(C.TZ)
        for vid, g in tr.groupby("vid"):
            out[(sym, names[vid])] = pd.Series(g.r.to_numpy(), index=pd.DatetimeIndex(g.t)).sort_index()
    return out


def pstats(s):
    st = stats(list(s.values))
    yrs = s.groupby(s.index.year).sum()
    t = s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 and s.std() > 0 else 0.0
    return dict(n=st["n"], r=st["r"], tot=st["tot"], dd=st["dd"], t=t, ypos=int((yrs > 0).sum()), ny=len(yrs))


def split(s):
    return s[s.index < TRAIN_END], s[(s.index >= TRAIN_END) & (s.index < HOLD_END)], s[s.index >= HOLD_END]


def fmt(p):
    return f"n={p['n']:4d} R/tr={p['r']:+.3f} tot={p['tot']:+6.1f} DD={p['dd']:5.1f} yrs+ {p['ypos']}/{p['ny']}"


def maven_rate(s, usd, starts, months=12, trail=250.0, daily=150.0):
    """Share of monthly-start $5k accounts breached within `months` (balance-based), and mean P&L $."""
    tt, rr = s.index, s.values * usd
    res = []
    for st in starts:
        en = st + pd.DateOffset(months=months)
        m = (tt >= st) & (tt < en)
        bal = peak = 0.0
        day, ds, br = None, 0.0, False
        for t, p in zip(tt[m], rr[m]):
            d = t.date()
            if d != day:
                day, ds = d, bal
            bal += p
            peak = max(peak, bal)
            if bal < peak - trail or bal < ds - daily:
                br = True
                break
        res.append((br, -trail if br else bal))
    if not res:
        return np.nan, np.nan
    return float(np.mean([b for b, _ in res])), float(np.mean([p for _, p in res]))


def s3_trades(xau, eur):
    """S3 baseline (stop or 16:00) and S3 with breakeven at +1R, with regime features per trade."""
    from .s3exits import entries, sim
    b = Bars(xau)
    x, dc = X(b), DayCtx(b)
    d = dc.d
    a14, a100 = atr(d, 14).shift(1), atr(d, 100).shift(1)
    ma200 = d.close.rolling(200).mean().shift(1)
    ma50 = d.close.rolling(50).mean().shift(1)
    pc = d.close.shift(1)
    ed = daily_from(eur)
    eur_tr = np.sign(ed.close.shift(1) - ed.close.rolling(50).mean().shift(1))
    rows = []
    cost = lab.SPREAD["XAUUSD"]
    for t in entries(b, x, dc):
        td = t["td"]
        r0, _, _ = sim(b, t, {}, cost)
        r1, _, _ = sim(b, t, {"be": 1.0}, cost)
        rows.append(dict(t=b.idx[t["i"]], side=t["side"], base=r0, be1=r1,
                         atr_ratio=a14.get(td, np.nan) / a100.get(td, np.nan),
                         ma200=t["side"] * np.sign(pc.get(td, np.nan) - ma200.get(td, np.nan)),
                         strength=t["side"] * (pc.get(td, np.nan) - ma50.get(td, np.nan)) / a14.get(td, np.nan),
                         usd=-t["side"] * eur_tr.get(td, np.nan),   # +1 = the dollar is moving against the trade's gold direction (good)
                         dow=pd.Timestamp(td).dayofweek))
    return pd.DataFrame(rows).set_index("t")


def regime_report(df):
    print("\n## S3 regime filters (chosen on TRAIN only; HOLD/SEEN shown for every filter, no re-choosing)")
    filters = {"none": lambda q: q.base == q.base}
    for th in (0.8, 0.9, 1.0, 1.1, 1.2):
        filters[f"atr14/atr100 >= {th}"] = lambda q, th=th: q.atr_ratio >= th
        filters[f"atr14/atr100 < {th}"] = lambda q, th=th: q.atr_ratio < th
    filters["with 200-day trend"] = lambda q: q.ma200 > 0
    filters["against 200-day trend"] = lambda q: q.ma200 < 0
    for th in (0.5, 1.0, 2.0, 3.0):
        filters[f"trend strength >= {th} ATR"] = lambda q, th=th: q.strength >= th
        filters[f"trend strength < {th} ATR"] = lambda q, th=th: q.strength < th
    filters["dollar trend agrees (EURUSD MA50)"] = lambda q: q.usd > 0
    filters["dollar trend disagrees"] = lambda q: q.usd < 0
    for dw in range(5):
        filters[f"skip {['Mon', 'Tue', 'Wed', 'Thu', 'Fri'][dw]}"] = lambda q, dw=dw: q.dow != dw
    rows = []
    for name, f in filters.items():
        q = df[f(df)]
        for col in ("base", "be1"):
            s = q[col]
            tr, ho, se = split(s)
            rows.append((name, col, pstats(tr), pstats(ho), pstats(se)))
    base_n = len(split(df.base)[0])
    for name, col, a, b_, c in rows:
        print(f"  {name:36s} {col:4s} TRAIN {fmt(a)} | HOLD {fmt(b_)} | SEEN {fmt(c)}")
    ok = [r for r in rows if r[2]["n"] >= 0.5 * base_n and r[0] != "none"]
    best = sorted(ok, key=lambda r: -r[2]["t"])[:5]
    print("\n  Top 5 filters by TRAIN t-stat, and what happened next:")
    for name, col, a, b_, c in best:
        print(f"   {name} ({col}): TRAIN {a['r']:+.3f} -> HOLD {b_['r']:+.3f} -> SEEN {c['r']:+.3f}")
    return best


def select():
    allv = load_grid()
    print(f"{len(allv)} variant-market series loaded")
    rows = []
    for (sym, name), s in allv.items():
        tr, ho, se = split(s)
        rows.append(dict(sym=sym, name=name, **{f"{k}_tr": v for k, v in pstats(tr).items()},
                         **{f"{k}_ho": v for k, v in pstats(ho).items()}, **{f"{k}_se": v for k, v in pstats(se).items()}))
    res = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    res.to_csv("results/search3_all.csv.gz", index=False)

    # 1) honest test of the whole search: of variants that look good on TRAIN, how many stay positive in HOLD?
    good = res[(res.n_tr >= 80) & (res.r_tr >= 0.05) & (res.ypos_tr >= 3)].copy()
    print(f"\n## {len(good)} of {len(res)} variant-markets pass the TRAIN screen (n>=80, R/tr>=+0.05, >=3 of 5 years up)")
    if len(good):
        print(f"   of those, positive in HOLD: {(good.r_ho > 0).mean():.0%} (coin-flip would be ~50%); "
              f"HOLD R/tr median {good.r_ho.median():+.3f}; positive in SEEN: {(good.r_se > 0).mean():.0%}")
        allpos = res[res.n_tr >= 80]
        print(f"   for comparison, all variants with n>=80: positive in HOLD {(allpos.r_ho > 0).mean():.0%}")
        print("   by family (TRAIN-screened):")
        good["fam"] = good.name.str.split(" ").str[0]
        for fam, g in good.groupby("fam"):
            print(f"     {fam:12s} {len(g):4d} picks, HOLD positive {(g.r_ho > 0).mean():.0%}, HOLD R/tr median {g.r_ho.median():+.3f}")
        print("   by market:")
        for sym, g in good.groupby("sym"):
            print(f"     {sym} {len(g):4d} picks, HOLD positive {(g.r_ho > 0).mean():.0%}, HOLD R/tr median {g.r_ho.median():+.3f}")

    top = good.sort_values("t_tr", ascending=False).head(60)
    print("\n## Top 60 by TRAIN t-stat (chosen on TRAIN only) -> HOLD -> SEEN")
    for _, q in top.iterrows():
        print(f"  {q.sym} {q['name'][:80]:80s} TRAIN n={q.n_tr} {q.r_tr:+.3f} | HOLD n={q.n_ho} {q.r_ho:+.3f} | SEEN n={q.n_se} {q.r_se:+.3f}")

    # 2) S3 and regime filters
    xau, eur = load("XAUUSD"), load("EURUSD")
    s3 = s3_trades(xau, eur)
    regime_report(s3)

    # 3) portfolio: S3 (BE at +1R) + greedy add from TRAIN picks, chosen on TRAIN by total R / maxDD
    s3s = s3.be1.copy()
    pool = {f"{q.sym} {q['name']}": allv[(q.sym, q['name'])] for _, q in top.iterrows()}

    def score(series_list):
        s = pd.concat(series_list).sort_index()
        tr = s[s.index < TRAIN_END]
        p = pstats(tr)
        return p["tot"] / max(p["dd"], 1.0), s

    chosen = []
    cur, _ = score([s3s])
    while len(chosen) < 6:
        best = None
        for k, v in pool.items():
            if k in chosen or any(k.split(" ")[0] == c.split(" ")[0] and k.split("|")[0] == c.split("|")[0] and k[:40] == c[:40] for c in chosen):
                continue
            sc, _ = score([s3s] + [pool[c] for c in chosen] + [v])
            if best is None or sc > best[0]:
                best = (sc, k)
        if best is None or best[0] <= cur * 1.05:
            break
        chosen.append(best[1])
        cur = best[0]
    print(f"\n## Portfolio chosen on TRAIN: S3 gold (breakeven +1R) + {len(chosen)} more")
    for c in chosen:
        print("   + " + c[:110])
    starts = {"train": pd.date_range("2016-02-01", "2019-12-01", freq="MS", tz=C.TZ),
              "hold": pd.date_range("2021-01-01", "2022-12-01", freq="MS", tz=C.TZ),
              "seen": pd.date_range("2024-01-01", "2025-12-01", freq="MS", tz=C.TZ)}
    for label_, parts in (("S3 baseline (hold to 16:00)", [s3.base]), ("S3 breakeven +1R", [s3s]),
                          ("Portfolio", [s3s] + [pool[c] for c in chosen])):
        s = pd.concat(parts).sort_index()
        tr, ho, se = split(s)
        print(f"\n  {label_}\n    TRAIN {fmt(pstats(tr))}\n    HOLD  {fmt(pstats(ho))}\n    SEEN  {fmt(pstats(se))}")
        for usd in (10, 15, 25):
            line = []
            for per, st in starts.items():
                br, pnl = maven_rate(s, usd, st)
                line.append(f"{per} breach {br:.0%} avg {pnl:+.0f}$")
            print(f"    Maven $5k, ${usd}/trade, 12-month accounts: " + " | ".join(line))
    print("\nNote: the portfolio and filters were chosen on TRAIN only; HOLD is the honest test.")


if __name__ == "__main__":
    if os.environ.get("MODE") == "grid":
        grid(os.environ["SYMBOL"], os.environ["PART"])
    else:
        select()
