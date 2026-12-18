from scanner import journal


def test_rows_only_recommended():
    st = {"alerts": [{"key": "a1", "grade": "A+", "model": "Silver Bullet", "confirmed_at": "2026-12-17T03:05:00-05:00",
                      "symbol": "XAUUSD", "direction": "sell", "entry": 3681.44, "stop": 3687.62, "t1": 3664.0,
                      "result": "not filled", "result_r": 0.0},
                     {"key": "r1", "grade": "Risky", "confirmed_at": "2026-12-17T03:05:00-05:00", "symbol": "XAUUSD"}],
          "paper": [{"key": "p1", "code": "S3", "time": "2026-12-17T08:00:00-05:00", "symbol": "XAUUSD", "side": -1,
                     "entry": 3690.0, "stop": 3727.0, "target": None, "result": None, "result_r": None},
                    {"key": "p2", "code": "S1", "time": "2026-12-17T02:35:00-05:00", "symbol": "EURUSD", "side": -1,
                     "entry": 1.0674, "stop": 1.0682, "target": None, "silent": True}]}
    rs = journal.rows(st)
    assert [r["id"] for r in rs] == ["a1", "p1"]
    assert rs[0]["melbourne"] == "2026-12-17 19:05" and rs[1]["result"] == "open"
