import json
import pandas as pd
from scanner import run, alerts


def test_zone_reversal(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "zones.json").write_text(json.dumps([{"name": "z", "symbol": "GBPUSD", "side": "sell", "trigger": 1.2800,
        "confirm_below": 1.2785, "invalid_above": 1.2826, "target": 1.2735, "after": "2026-12-17 07:02", "expires": "2026-12-17 11:00"}]))
    idx = pd.date_range("2026-12-17 07:00", periods=6, freq="5min", tz="America/New_York")
    df = pd.DataFrame({"open": [1.279, 1.2795, 1.281, 1.2805, 1.279, 1.278], "high": [1.2795, 1.281, 1.2815, 1.2806, 1.2792, 1.2785],
                       "low": [1.2785, 1.279, 1.2800, 1.2788, 1.2778, 1.2775], "close": [1.2795, 1.281, 1.2805, 1.279, 1.278, 1.2778]}, index=idx)
    sent = []
    monkeypatch.setattr(alerts, "send", lambda m: sent.append(m) or True)
    st = {"sent": {}}
    run.zone_watch(st, {"GBPUSD": df}, idx[-1] + pd.Timedelta(minutes=5))
    assert len(sent) == 1 and "REVERSAL CONFIRMED" in sent[0] and "1.2818" in sent[0]
    run.zone_watch(st, {"GBPUSD": df}, idx[-1] + pd.Timedelta(minutes=10))
    assert len(sent) == 1
