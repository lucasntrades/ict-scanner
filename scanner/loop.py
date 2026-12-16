"""Run scans back to back through an extra-aware session (see config.EXTRA_SESSIONS)."""
import os
import time

import pandas as pd

from . import alerts, config as C, run

os.environ["LOOP"] = "1"


def main():
    ends = [pd.Timestamp(b, tz=C.TZ) for a, b in C.EXTRA_SESSIONS]
    end = max(ends)
    st = run.load_state()
    print(f"looping until {end}")
    alerts._CHAT = alerts._CHAT or st.get("chat_id")
    alerts.send(f"👀 Extra-aware mode is on for NY AM until {end:%H:%M} NY. Checking every 3 minutes. "
                "You'll also get B-grade setups and every sweep at a level, each labelled with its grade.")
    while pd.Timestamp.now(tz=C.TZ) < end:
        t0 = time.time()
        try:
            run.main(st=st)
        except Exception as e:  # keep watching even if one scan fails
            print(f"scan failed: {e}")
        time.sleep(max(10, C.LOOP_SECONDS - (time.time() - t0)))


if __name__ == "__main__":
    main()
