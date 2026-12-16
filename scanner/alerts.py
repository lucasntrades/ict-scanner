"""Alert formatting and delivery (Telegram, with console fallback)."""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

from . import config as C


def fmt(symbol: str, x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:.{C.SYMBOLS[symbol]['digits']}f}"


def pips(symbol: str, a: float, b: float) -> str:
    return f"{abs(a - b) / C.SYMBOLS[symbol]['pip']:.1f}"


GRADE_ICON = {"A+": "🟢🟢 A+", "A": "🟢 A", "B": "🟡 B", "Risky": "⚠️ RISKY", "Skip": "⛔"}


def setup_message(s, news: list[dict]) -> str:
    import pandas as pd
    f = lambda x: fmt(s.symbol, x)
    side = "SELL" if s.direction == "sell" else "BUY"
    expiry = s.confirmed_at + pd.Timedelta(minutes=C.ENTRY_EXPIRY_MIN)
    lines = [
        f"{GRADE_ICON[s.grade]} setup · {s.symbol} {side}",
        f"{s.model} · {s.killzone} · confirmed {s.confirmed_at:%H:%M} NY",
        "",
        f"Entry: {side.lower()} limit {f(s.entry)} (FVG {f(s.fvg[0])} to {f(s.fvg[1])})",
        f"Stop: {f(s.stop)} ({pips(s.symbol, s.entry, s.stop)} pips) · size {s.lots:.2f} lots for $25 risk",
        f"Target 1: {f(s.t1)} {s.t1_name or ''} ({s.rr:.1f}R)" if s.rr else "Target 1: none",
        f"Target 2: {f(s.t2)} {s.t2_name or ''}",
        f"Second chance (OTE): {f(min(s.ote))} to {f(max(s.ote))}",
        f"Cancel if not filled by {expiry:%H:%M} NY, or a candle closes beyond {f(s.sweep_extreme)}.",
        "",
        f"Why: swept {', '.join(s.swept)} at {s.sweep_time:%H:%M}"
        + (f", at {s.htf_array}" if s.htf_array else "")
        + f"; price in {s.premium_discount}; draw {s.draw or 'none'} {f(s.draw_price) if s.draw_price else ''}.",
    ]
    if s.confluences:
        lines.append("✅ " + " · ".join(s.confluences))
    for r in s.reasons:
        lines.append(f"❌ {r}")
    for w in s.warnings:
        lines.append(f"⚠️ {w}")
    for e in news:
        lines.append(f"📰 Red-folder {e['currency']} {e['title']} at {e['time']:%H:%M} NY. Maven: no trades 2 min either side.")
    if s.grade == "Risky":
        lines.append("Looks tradeable but breaks the rules above. Playbook says skip it, or trade it on demo only.")
    else:
        lines.append("⚠️ Unproven: these rules lost money in a 13-month backtest. Use this for chart study, not as a trade signal.")
    return "\n".join(lines)


def watch_message(w: dict) -> str:
    f = lambda x: fmt(w["symbol"], x)
    d = "sell" if w["direction"] == "sell" else "buy"
    return (f"👀 {w['symbol']} possible {d} model forming ({w['killzone']})\n"
            f"Swept {', '.join(w['swept'])} at {w['time']:%H:%M} NY, extreme {f(w['extreme'])}, at {w['htf']}.\n"
            f"Now waiting for a market structure shift with a fair value gap. Draw: {w['draw']} {f(w['draw_price'])}.")


def _tg(token: str, method: str):
    import urllib.error
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/{method}", timeout=20) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode() or "{}") | {"http": e.code}


def _discover_chat(token: str) -> str | None:
    """Without TELEGRAM_CHAT_ID, use the chat of the latest message sent to the bot."""
    token = token.strip()
    try:
        me = _tg(token, "getMe")
        if not me.get("ok"):
            print(f"Telegram rejected the bot token: {me.get('description')} (check TELEGRAM_BOT_TOKEN)")
            return None
        print(f"Telegram bot is @{me['result'].get('username')}")
        upd = _tg(token, "getUpdates")
        if not upd.get("ok") and upd.get("http") == 409:
            _tg(token, "deleteWebhook")
            upd = _tg(token, "getUpdates")
        res = upd.get("result", [])
        print(f"Telegram updates waiting: {len(res)} ({upd.get('description', 'ok')})")
        for u in reversed(res):
            for key in ("message", "edited_message", "channel_post", "my_chat_member"):
                chat = (u.get(key) or {}).get("chat", {})
                if chat.get("id"):
                    print(f"Sending to chat {chat.get('username') or chat.get('title') or chat['id']}")
                    return str(chat["id"])
    except Exception as e:
        print(f"Telegram chat lookup failed: {e}")
    return None


_CHAT: str | None = None


def send(text: str) -> bool:
    global _CHAT
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip() or None
    chat = os.environ.get("TELEGRAM_CHAT_ID") or _CHAT
    if token and not chat:
        chat = _CHAT = _discover_chat(token)
        if not chat:
            print("No Telegram chat found: open the bot named above in Telegram, tap Start, send hi.")
    print("-" * 60)
    print(text)
    if not token or not chat:
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "disable_web_page_preview": "true"}).encode()
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=20) as r:
            return json.loads(r.read().decode()).get("ok", False)
    except Exception as e:  # never crash the scan because an alert failed
        print(f"Telegram send failed: {e}")
        return False
