"""One live scan: fetch prices, find fresh setups, send alerts. Run every 5-15 minutes.

Env: TWELVEDATA_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, STATE_DIR (default ./state)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import alerts, config as C, data, ict, strategies, swing

STATE_DIR = Path(os.environ.get("STATE_DIR", "state"))
FRESH = pd.Timedelta(minutes=C.ENTRY_EXPIRY_MIN)


def load_state():
    p = STATE_DIR / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"sent": {}, "briefing": None, "daily_fetched": None}


def save_state(st, now):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # keep a week of alert keys
    cutoff = (now - pd.Timedelta(days=7)).isoformat()
    st["sent"] = {k: v for k, v in st["sent"].items() if v >= cutoff}
    (STATE_DIR / "state.json").write_text(json.dumps(st, indent=1))


def daily_history(symbol, st, today):
    """Daily bars for IPDA 20/40/60, refreshed once per trading day (saves API credits)."""
    p = STATE_DIR / f"daily_{symbol}.csv"
    if p.exists() and st.get("daily_fetched") == today:
        d = pd.read_csv(p, index_col=0, parse_dates=True)
        if len(d) >= 210:   # needs 200+ days for the swing 200-day filter (older caches held 90/150)
            return d
    try:
        d = data.twelvedata(symbol, "1day", 260)
        d.index = d.index.tz_localize(None).normalize()
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        d.to_csv(p)
        return d
    except Exception as e:
        print(f"daily fetch failed for {symbol}: {e}")
        return pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else None


def briefing(ctxs, now) -> str:
    lines = [f"☀️ ICT briefing {now:%a %d %b}, levels in play (NY time)"]
    for sym, ctx in ctxs.items():
        if ctx is None:
            continue
        t = ctx.idx[-1] + ict.M5
        px = float(ctx.c[-1])
        f = lambda x: alerts.fmt(sym, x)
        lines.append(f"\n{sym} at {f(px)}")
        for direction in ("sell", "buy"):
            ok, info, why = ict.bias_check(ctx, t, direction, px, px)
            d = "Sell" if direction == "sell" else "Buy"
            draw = f"draw {info['draw']} {f(info['draw_price'])}" if info["draw"] else "no draw"
            lines.append(f"  {d} side: {draw}; price in {info['pd']}")
        above, _ = ctx.live_levels(t, "BSL", 1)
        below, _ = ctx.live_levels(t, "SSL", 1)
        above = sorted({(x.price, x.name) for x in above if x.htf or 'Asia' in x.name})[:3]
        below = sorted({(x.price, x.name) for x in below if x.htf or 'Asia' in x.name}, reverse=True)[:3]
        lines.append("  Above: " + ", ".join(f"{n} {f(p)}" for p, n in above))
        lines.append("  Below: " + ", ".join(f"{n} {f(p)}" for p, n in below))
    lines.append("\nI'll alert when a sweep at these levels turns into a setup in the London or NY AM killzone.")
    return "\n".join(lines)


def track_alerts(st, ctxs, now):
    """Check every alert against what price did afterwards; report each result once."""
    for a in st.get("alerts", []):
        if a.get("result") not in (None, "open", "pending"):
            continue
        ctx = ctxs.get(a["symbol"])
        if ctx is None:
            continue
        s = ict.Setup(symbol=a["symbol"], direction=a["direction"], killzone="", sweep_time=pd.Timestamp(a["confirmed_at"]),
                      swept=[], sweep_extreme=a["sweep_extreme"], mss_time=pd.Timestamp(a["confirmed_at"]),
                      confirmed_at=pd.Timestamp(a["confirmed_at"]), entry=a["entry"], fvg=tuple(a["fvg"]), stop=a["stop"],
                      t1=a["t1"], t1_name=None, t2=None, t2_name=None, rr=a["rr"], ote=(0, 0), draw=None, draw_price=None,
                      premium_discount="", htf_array=None, smt=None, silver_bullet=False, valid=True)
        ict.simulate(ctx, s)
        a["result"], a["result_r"] = s.result, s.result_r
        if s.result in ("open", "pending"):
            continue
        icon = {"win": "✅", "loss": "❌", "time exit": "⏱", "not filled": "⚪", "cancelled": "⚪"}[s.result]
        text = {"win": f"hit target 1 (+{s.result_r:.1f}R)", "loss": "hit the stop (-1R)",
                "time exit": f"closed at 11:30 NY ({s.result_r:+.1f}R)", "not filled": "price never came back to the entry",
                "cancelled": "cancelled: price closed beyond the sweep before filling"}[s.result]
        if C.SEND_ICT_RESULTS:
            alerts.send(f"{icon} Result: {a['symbol']} {a['direction']} ({a['grade']}) from {pd.Timestamp(a['confirmed_at']):%H:%M} NY: {text}.")
    st["alerts"] = [a for a in st.get("alerts", []) if pd.Timestamp(a["confirmed_at"]) > now - pd.Timedelta(days=30)]


def scorecard(st, since) -> str | None:
    al = [a for a in st.get("alerts", []) if pd.Timestamp(a["confirmed_at"]) >= since]
    if not al:
        return None
    done = [a for a in al if a["result"] in ("win", "loss", "time exit")]
    r = sum(a["result_r"] for a in done)
    wins = sum(a["result"] == "win" for a in done)
    return (f"📊 Alerts since {since:%a %H:%M} NY: {len(al)} sent, {len(done)} filled, {wins} won, total {r:+.1f}R. "
            f"Not filled: {sum(a['result'] in ('not filled', 'cancelled') for a in al)}.")


def session_wrap(st, frames, ctxs, now, today):
    """Once a killzone has ended, say what happened, so silence never looks like a broken bot."""
    if now.day_of_week >= 5:
        return
    for kz, (a, b) in C.KILLZONES.items():
        start = now.normalize() + pd.Timedelta(hours=int(a[:2]), minutes=int(a[3:]))
        end = now.normalize() + pd.Timedelta(hours=int(b[:2]), minutes=int(b[3:]))
        key = f"wrap|{today}|{kz}"
        if not (end <= now < end + pd.Timedelta(hours=3)) or key in st["sent"]:
            continue
        counts = {}
        for sym, df in frames.items():
            p = C.SYMBOLS[sym]["smt"]
            for s in ict.find_setups(sym, df[df.index < end], partner=frames.get(p) if p else None,
                                     since=start, ctx=None):
                if s.killzone == kz:
                    counts[s.grade] = counts.get(s.grade, 0) + 1
        a_n = counts.get("A+", 0) + counts.get("A", 0)
        lines = [f"🕐 {kz} killzone finished ({a}-{b} NY)."]
        if a_n:
            lines.append(f"{a_n} A-grade setup(s) were alerted.")
        else:
            lines.append("No A-grade setups, so no trade alerts. Sitting out is part of the plan.")
        other = ", ".join(f"{counts[g]} {g}" for g in ("B", "Risky") if counts.get(g))
        if other:
            lines.append(f"Lower-grade patterns seen and filtered out: {other}.")
        sc = scorecard(st, start)
        if sc:
            lines.append(sc)
        lines.append("The bot is running normally.")
        if alerts.send("\n".join(lines)):
            st["sent"][key] = now.isoformat()


def zone_watch(st, frames, now):
    """Lucas's reversal zones (zones.json): after `after`, price trades into `trigger`, then a 5-min candle
    closes back beyond `confirm_below` -> alert with entry/stop/target. A 5-min close past `invalid_above` kills it."""
    p = Path("zones.json")
    if not p.exists():
        return
    try:
        zones = json.loads(p.read_text())
    except Exception as e:
        print(f"zones.json unreadable: {e}")
        return
    for z in zones:
        df = frames.get(z["symbol"])
        a, b = pd.Timestamp(z["after"], tz=C.TZ), pd.Timestamp(z["expires"], tz=C.TZ)
        if df is None or not (a <= now <= b):
            continue
        sym, sell = z["symbol"], z["side"] == "sell"
        key = f"zone|{z['name']}|{z['after']}"
        if key in st["sent"]:
            continue
        w = df[df.index >= a]
        sgn = 1 if sell else -1
        touched = None
        for t, bar in w.iterrows():
            if sgn * (bar.close - z["invalid_above"]) > 0:
                if alerts.send(f"❌ {z['name']}: a 5-min candle closed {'above' if sell else 'below'} "
                               f"{alerts.fmt(sym, z['invalid_above'])} at {t:%H:%M} NY. The idea is dead, don't take it."):
                    st["sent"][key] = now.isoformat()
                break
            if touched is None and ((bar.high >= z["trigger"]) if sell else (bar.low <= z["trigger"])):
                touched = t
            if touched is not None and t > touched - pd.Timedelta(minutes=1) and sgn * (z["confirm_below"] - bar.close) > 0:
                if now - t > pd.Timedelta(minutes=20):
                    st["sent"][key] = now.isoformat()
                    break
                ext = w[w.index <= t].high.max() if sell else w[w.index <= t].low.min()
                pip = C.SYMBOLS[sym]["pip"]
                stop = ext + sgn * 3 * pip
                entry = bar.close
                risk_p = abs(stop - entry) / pip
                rr = abs(entry - z["target"]) / abs(stop - entry)
                lots = 25 / (risk_p * 10) if risk_p else 0
                f = lambda x: alerts.fmt(sym, x)
                msg = (f"🎯 {z['name']}: REVERSAL CONFIRMED\n"
                       f"Price reached {f(z['trigger'])}, then the {t:%H:%M} NY 5-min candle closed back below {f(z['confirm_below'])}.\n"
                       f"{'SELL' if sell else 'BUY'} around {f(entry)}\nStop: {f(stop)} (above the spike high {f(ext)}, {risk_p:.1f} pips)\n"
                       f"Target: {f(z['target'])} ({rr:.1f}R)\nSize for $25 risk: {lots:.2f} lots\n"
                       f"Your own idea, not a tested strategy. Check the chart first.")
                if alerts.send(msg):
                    st["sent"][key] = now.isoformat()
                    sg = strategies._sig("ZONE", sym, -sgn, t + pd.Timedelta(minutes=5), entry, stop, z["target"], b,
                                         z["name"])
                    sg["key"] = key
                    st.setdefault("paper", []).append(sg)
                break


def paper_signals(st, frames, dailies, now):
    """The four holdout-tested strategies: send fresh signals, then report results."""
    paper = st.setdefault("paper", [])
    known = {p["key"] for p in paper}
    for sym, df in frames.items():
        try:
            sigs = strategies.check(sym, df, dailies.get(sym), now)
        except Exception as e:
            print(f"strategy check failed for {sym}: {e}")
            continue
        for sg in sigs:
            if sg["key"] in known:
                continue
            if now - pd.Timestamp(sg["time"]) > strategies.FRESH:
                print(f"late, not sent: {sg['key']} at {sg['time']}")
                sg["late"] = True
            elif sym not in C.PAPER_SEND:
                print(f"tracked silently: {sg['key']}")
                sg["silent"] = True
            elif not alerts.send(strategies.message(sg)):
                continue
            elif C.CALL_ON_SIGNAL:
                alerts.call(f"Jarvis here. Paper signal. {sg['symbol'][:3]} {sg['symbol'][3:]}, "
                            f"{'buy' if sg['side'] > 0 else 'sell'}, strategy {sg['code']}. Check Telegram.")
            paper.append(sg)
            known.add(sg["key"])
    for sg in paper:
        if sg.get("result") is not None or sg["symbol"] not in frames:
            continue
        res = strategies.outcome(sg, frames[sg["symbol"]], now)
        if res:
            sg["result"], sg["result_r"] = res
            if not sg.get("late") and not sg.get("silent"):
                icon = "✅" if res[1] > 0 else "❌" if res[1] < 0 else "➖"
                alerts.send(f"{icon} Paper result: {sg['code']} {sg['symbol']} {'buy' if sg['side'] > 0 else 'sell'} "
                            f"from {pd.Timestamp(sg['time']):%H:%M} NY: {res[0]}, {res[1]:+.2f}R.")
    cutoff = (now - pd.Timedelta(days=60)).isoformat()
    st["paper"] = [p for p in paper if p["time"] >= cutoff]


def in_loop_window(now) -> bool:
    return any(ict.in_window(now, a, b) for a, b in C.LOOP_WINDOWS.values())


def extra_mode(now) -> bool:
    return any(pd.Timestamp(a, tz=C.TZ) <= now <= pd.Timestamp(b, tz=C.TZ) for a, b in C.EXTRA_SESSIONS)


def main(now: pd.Timestamp | None = None, st: dict | None = None):
    now = now or pd.Timestamp.now(tz=C.TZ)
    extra = extra_mode(now)
    if extra and os.environ.get("LOOP") != "1" and os.environ.get("GITHUB_ACTIONS"):
        print("extra-aware session loop is handling this window")
        return 0
    if C.KILLZONE_LOOP and os.environ.get("LOOP") != "1" and os.environ.get("GITHUB_ACTIONS") and in_loop_window(now):
        print("killzone loop is handling this window")
        return 0
    st = st if st is not None else load_state()
    # Telegram only keeps the "hi" message for 24 hours, so remember the chat once found
    if st.get("chat_id") and not os.environ.get("TELEGRAM_CHAT_ID"):
        alerts._CHAT = st["chat_id"]
    if os.environ.get("SEND_TEST") == "1":
        ok = alerts.send(f"✅ ICT scanner connected ({now:%H:%M} NY). Watching EURUSD, GBPUSD and XAUUSD.")
        print("test message sent" if ok else "test message FAILED")
        if alerts.call("Jarvis here. This is a test call from your trading bot. Calls are working."):
            print("test call placed")
    today = str(ict.trading_date(pd.DatetimeIndex([now]))[0].date())
    if now.day_of_week == 5 or (now.day_of_week == 4 and now.hour >= 17) or (now.day_of_week == 6 and now.hour < 17):
        print("market closed")
        return 0
    if today[5:] in C.MARKET_HOLIDAYS:
        print("market holiday: no trading today")
        return 0

    frames, ctxs = {}, {}
    for sym in C.SYMBOLS:
        try:
            frames[sym] = data.drop_open_bar(data.twelvedata(sym), now)
        except Exception as e:
            print(f"fetch failed for {sym}: {e}")
    dailies = {sym: daily_history(sym, st, today) for sym in frames}
    st["daily_fetched"] = today
    for sym, df in frames.items():
        d = dailies.get(sym)
        ctxs[sym] = ict.Context(df, d.tail(150) if d is not None else None, sym)   # ICT keeps its 150-day view

    events = data.news_events()

    # morning briefing once per weekday
    if st.get("briefing") != today and ict.in_window(now, C.BRIEFING_AT, "11:00") and now.day_of_week < 5:
        if alerts.send(briefing(ctxs, now)):
            st["briefing"] = today

    since = now - pd.Timedelta(hours=3)
    for sym, df in frames.items():
        ctx = ctxs[sym]
        partner_sym = C.SYMBOLS[sym]["smt"]
        partner = frames.get(partner_sym) if partner_sym else None
        setups = ict.find_setups(sym, df, partner=partner, since=since, ctx=ctx)
        setup_sweeps = {(s.direction, s.sweep_time) for s in setups if s.grade in ('A+', 'A', 'Risky')}
        for s in setups:
            if now - s.confirmed_at > FRESH or s.key() in st["sent"]:
                continue
            news = data.news_near(events, sym, s.confirmed_at, C.NEWS_WINDOW_MIN)
            if news and s.grade in ("A+", "A"):
                s.reasons.append("red-folder news inside the trade window")
                s.grade, s.valid = "Risky", False
            grades = C.SEND_GRADES + (("B",) if extra else ())
            if s.grade in grades or (C.SEND_RISKY and s.grade == "Risky"):
                if s.grade == "Risky" and not extra:
                    # at most one risky warning per market per killzone
                    rk = f"riskykz|{sym}|{today}|{s.killzone}"
                    if rk in st["sent"]:
                        continue
                    st["sent"][rk] = now.isoformat()
                if alerts.send(alerts.setup_message(s, news, float(df.close.iloc[-1]))):
                    st["sent"][s.key()] = now.isoformat()
                    st.setdefault("alerts", []).append(dict(
                        key=s.key(), symbol=sym, direction=s.direction, grade=s.grade, model=s.model,
                        confirmed_at=s.confirmed_at.isoformat(), entry=s.entry, stop=s.stop, t1=s.t1,
                        rr=s.rr, sweep_extreme=s.sweep_extreme, fvg=list(s.fvg), result=None, result_r=None))
        for w in (ict.recent_sweeps(sym, ctx, len(df), bars=4, major_only=not extra) if C.SEND_WATCHES or extra else []):
            k = f"watch|{w['symbol']}|{w['direction']}|{w['time'].isoformat()}"
            if k in st["sent"] or (w["direction"], w["time"]) in setup_sweeps:
                continue
            # one watch alert per symbol/direction per killzone
            kz_key = f"watchkz|{sym}|{w['direction']}|{today}|{w['killzone']}"
            if kz_key in st["sent"] and not extra:
                continue
            if alerts.send(alerts.watch_message(w)):
                st["sent"][k] = st["sent"][kz_key] = now.isoformat()
    for u in ict.USER_LEVELS:
        df = frames.get(u["symbol"])
        if df is None:
            continue
        key = f"userlevel|{u['symbol']}|{u['price']}|{today}"
        recent = df[df.index >= now - pd.Timedelta(minutes=20)]
        hit = (recent.high.max() >= u["price"]) if u["side"] == "sell" else (recent.low.min() <= u["price"])
        if len(recent) and hit and key not in st["sent"]:
            msg = (f"📍 {u['symbol']} hit your level {alerts.fmt(u['symbol'], u['price'])} ({u['side']} idea"
                   + (f", {u['note']}" if u.get("note") else "") + ").\nNow watch for a 5-minute structure shift "
                   f"{'down' if u['side'] == 'sell' else 'up'} with a fair value gap. I'll send a full alert if it grades A.")
            if alerts.send(msg):
                st["sent"][key] = now.isoformat()
    paper_signals(st, frames, dailies, now)
    try:
        swing.check(st, frames, dailies, now, fetch=lambda td: data.twelvedata_td(td, "1h", 400), send=alerts.send,
                    fetch_daily=lambda td: data.twelvedata_td(td, "1day", 260))
    except Exception as e:
        print(f"swing check failed: {e}")
    try:
        zone_watch(st, frames, now)
    except Exception as e:
        print(f"zone watch failed: {e}")
    track_alerts(st, ctxs, now)
    session_wrap(st, frames, ctxs, now, today)
    if alerts._CHAT:
        st["chat_id"] = alerts._CHAT
    save_state(st, now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
