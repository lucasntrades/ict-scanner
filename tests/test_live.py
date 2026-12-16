"""Live run end to end with the network stubbed out."""
import pandas as pd
from scanner import run, data, config as C
from tests.test_synthetic import random_walk, inject_sell_model


def test_live_run_sends_setup_once(tmp_path, monkeypatch, capsys):
    eur, _ = inject_sell_model(random_walk())
    gbp = random_walk(seed=9, start=1.27)
    xau = random_walk(seed=5, start=2650, vol=0.6)
    frames = {"EURUSD": eur, "GBPUSD": gbp, "XAUUSD": xau}

    def fake_td(sym, interval="5min", outputsize=5000, api_key=None):
        df = frames[sym]
        if interval == "1day":
            from scanner.ict import resample_daily
            return resample_daily(df).tz_localize(C.TZ)
        return df
    monkeypatch.setattr(data, "twelvedata", fake_td)
    monkeypatch.setattr(data, "news_events", lambda: [])
    monkeypatch.setattr(run, "STATE_DIR", tmp_path)
    now = pd.Timestamp("2026-10-14 03:31", tz=C.TZ)
    run.main(now)
    out = capsys.readouterr().out
    assert "EURUSD SELL" in out and "ICT briefing" in out
    run.main(now + pd.Timedelta(minutes=5))
    assert "EURUSD SELL" not in capsys.readouterr().out  # no duplicate alert


def test_session_wrap_once(tmp_path, monkeypatch, capsys):
    eur, _ = inject_sell_model(random_walk())
    frames = {"EURUSD": eur, "GBPUSD": random_walk(seed=9, start=1.27), "XAUUSD": random_walk(seed=5, start=2650, vol=0.6)}
    monkeypatch.setattr(data, "twelvedata", lambda sym, interval="5min", outputsize=5000, api_key=None:
                        __import__("scanner.ict", fromlist=["x"]).resample_daily(frames[sym]).tz_localize(C.TZ) if interval == "1day" else frames[sym])
    monkeypatch.setattr(data, "news_events", lambda: [])
    monkeypatch.setattr(run, "STATE_DIR", tmp_path)
    now = pd.Timestamp("2026-10-14 05:12", tz=C.TZ)
    run.main(now)
    assert "London killzone finished" in capsys.readouterr().out
    run.main(now + pd.Timedelta(minutes=10))
    assert "London killzone finished" not in capsys.readouterr().out
