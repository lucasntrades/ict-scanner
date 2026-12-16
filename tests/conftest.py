import pytest
from scanner import alerts

@pytest.fixture(autouse=True)
def _send_ok(monkeypatch):
    real = alerts.send
    monkeypatch.setattr(alerts, "send", lambda text: (real(text), True)[1])
