"""Run scans back to back through an extra-aware session (see config.EXTRA_SESSIONS)."""
import os
import time

import pandas as pd

from . import alerts, config as C, run

os.environ["LOOP"] = "1"


def killzone_end(now):
    """End of the killzone we're in (or about to enter within 15 min), else None."""
    for kz, (a, b) in C.LOOP_WINDOWS.items():
        start = now.normalize() + pd.Timedelta(hours=int(a[:2]), minutes=int(a[3:]))
        end = now.normalize() + pd.Timedelta(hours=int(b[:2]), minutes=int(b[3:]))
        if start - pd.Timedelta(minutes=15) <= now < end:
            return end + pd.Timedelta(minutes=5)
    return None


def main():
    now = pd.Timestamp.now(tz=C.TZ)
    if os.environ.get("MODE") == "killzone":
        if not C.KILLZONE_LOOP:
            print("killzone loop is switched off (config.KILLZONE_LOOP)")
            return
        end = killzone_end(now)
        if run.extra_mode(now) or (end is not None and run.extra_mode(end - pd.Timedelta(minutes=10))):
            print("the extra-aware session loop covers this killzone")
            return
        if end is None or now.day_of_week >= 5:
            print("not in a killzone")
            return
        st = run.load_state()
        print(f"looping until {end}")
        _loop(st, end)
        return
    ends = [pd.Timestamp(b, tz=C.TZ) for a, b in C.EXTRA_SESSIONS]
    end = max(ends)
    st = run.load_state()
    print(f"looping until {end}")
    alerts._CHAT = alerts._CHAT or st.get("chat_id")
    alerts.send(f"👀 Extra-aware mode is on for NY AM until {end:%H:%M} NY. Checking 20 seconds after every 5-minute candle closes. "
                "You'll also get B-grade setups and every sweep at a level, each labelled with its grade.")
    _loop(st, end)


def _loop(st, end):
    while pd.Timestamp.now(tz=C.TZ) < end:
        t0 = time.time()
        try:
            run.main(st=st)
        except Exception as e:  # keep watching even if one scan fails
            print(f"scan failed: {e}")
        time.sleep(_until_next_close())


def _until_next_close(offset=C.CLOSE_OFFSET_S):
    """Seconds until just after the next 5-minute candle closes, so a signal is seen ~20 s after it forms."""
    now = time.time()
    nxt = (now // 300 + 1) * 300 + offset
    return max(5, nxt - now)


if __name__ == "__main__":
    main()
