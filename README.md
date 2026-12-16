# ICT setup scanner

Watches EURUSD, GBPUSD and XAUUSD around the clock and sends a Telegram alert when the
ICT market maker model from the playbook forms. It only alerts; it never trades.

**What it alerts**
- ☀️ Morning briefing (after 01:30 New York time): draw on liquidity and key levels per market.
- 👀 Watch: inside a killzone, price swept a liquidity level at a higher-timeframe PD array, with bias in favour.
- 🎯 Setup: sweep, then a 5-minute market structure shift with displacement and a fair value gap.
  Gives entry (FVG), stop (beyond the sweep), targets (≥2R), OTE second chance, SMT, Silver Bullet and red-folder news.

**Rules** are in `scanner/config.py` and `scanner/ict.py`, following playbook v1. Values marked [guess] are for tuning.

**Not automated yet:** spotting the original consolidation and re-accumulation ranges (playbook step 5). Check those on the chart.

## Running
GitHub Actions runs `python -m scanner.run` on the schedule in `.github/workflows/scan.yml`.
Repository secrets: `TWELVEDATA_API_KEY`, `TELEGRAM_BOT_TOKEN` (and optionally `TELEGRAM_CHAT_ID`; if missing, the bot uses the chat that last messaged it).
Twelve Data free tier: 800 credits a day; each scan uses 3, plus 3 once a day for daily bars.

## Replay on your own history
Export M1 or M5 bars from MT5 (View > Symbols > Bars > Export) and run:

    python -m scanner.replay EURUSD EURUSD_M5.csv --partner-csv GBPUSD_M5.csv

It prints every alert the scanner would have sent and how each played out (fill, stop or target 1).

## Tests
    python -m pytest -q tests
