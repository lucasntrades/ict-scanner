# ICT setup scanner

Watches EURUSD, GBPUSD and XAUUSD around the clock and sends a Telegram alert when the
ICT market maker model from the playbook forms. It only alerts; it never trades.

**What it alerts**
- ☀️ Morning briefing (after 01:30 New York time): draw on liquidity and key levels per market.
- 👀 Watch: inside a killzone, price swept a liquidity level at a higher-timeframe PD array, with bias in favour.
- 🎯 Setup: sweep, then a 5-minute market structure shift with displacement and a fair value gap.
  Gives entry (FVG), stop (beyond the sweep), targets (≥2R), OTE second chance, SMT, Silver Bullet and red-folder news.

**Setups it finds:** the market maker / ICT 2022 model (sweep, MSS with displacement, FVG) and the Silver Bullet
(first FVG after a sweep in 03-04, 10-11, 14-15 NY). Entry is the FVG midpoint (consequent encroachment), stop beyond the sweep,
target 1 is the nearest liquidity at least 10 pips / $5 away and at least 2R.

**Grading.** Hard rules (all must pass): daily draw on liquidity, premium/discount, sweep at a higher-timeframe PD array,
London or NY AM killzone, displacement, 2R+, stop fits $25 at 0.01 lots, no red-folder news. Confluences score one point each:
SMT, Silver Bullet hour, strong displacement, major level swept (weekly/IPDA/daily/4H), FVG inside OTE, entry on the right side
of the midnight open, Judas swing, London range raided at NY. Unicorn is shown but not scored.
A+ = 5+, A = 4 (alerted). B = fewer (not sent). Risky = looks good but breaks 1-2 hard rules (one warning per market per killzone).

Backtest, 25 Oct to 16 Dec 2026 (all Twelve Data's free tier serves), no spread or news filter: A+/A setups
19 found, 8 filled, +11.2R. B setups lost (-6.5R on 32 fills), Risky lost (-8.8R on 41). Far too small a sample to trust yet.

**13-month backtest (Dukascopy, Nov 2025 to Dec 2026, after spread): A+/A setups LOST** -48R over 165 filled
trades (13% win rate), on every market. More confluences did not help. Treat alerts as chart-study prompts, not signals,
until a variant passes an out-of-sample test.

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
