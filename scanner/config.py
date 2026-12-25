"""Settings for the ICT setup scanner. Rules follow the ICT market maker model playbook (v1).

Anything marked [guess] is a playbook guess we expect to tune after backtesting.
"""

TZ = "America/New_York"

# Twelve Data symbol, pip size, stop buffer (price units), SMT partner
SYMBOLS = {
    "EURUSD": {"td": "EUR/USD", "pip": 0.0001, "buffer": 0.0001, "smt": "GBPUSD", "digits": 5},
    "GBPUSD": {"td": "GBP/USD", "pip": 0.0001, "buffer": 0.0001, "smt": "EURUSD", "digits": 5},
    "XAUUSD": {"td": "XAU/USD", "pip": 0.1, "buffer": 0.30, "smt": None, "digits": 2},
}

# Killzones in New York time (start, end) as "HH:MM". Trades only form inside these.
KILLZONES = {
    "London": ("02:00", "05:00"),
    "NY AM": ("07:00", "11:00"),
}
# Silver Bullet hours (logged on the alert, not required)
SILVER_BULLET = [("03:00", "04:00"), ("10:00", "11:00"), ("14:00", "15:00")]

# Asia range used as liquidity (NY time, previous evening to midnight)
ASIA = ("20:00", "00:00")

SWEEP_CLOSE_BACK_BARS = 3        # sweep: close back inside within 3 bars [guess]
MSS_MAX_BARS = 12                # MSS within 60 minutes of the sweep (12 x M5) [guess]
DISPLACEMENT_MULT = 1.5          # body >= 1.5x 20-bar average body [guess]
MIN_RR = 2.0                     # target 1 must be at least 2R
ENTRY_EXPIRY_MIN = 60            # cancel the limit if not filled in 60 minutes (backtest: 60 beat 30 and 120)
ENTRY_MODE = "ce"               # FVG entry: "ce" = 50% (consequent encroachment), "near" = first touch, "far" = far edge
HTF_NEAR_ADR = 0.10              # sweep counts as "at the HTF PD array" within 0.10 x ADR [guess]
DRAW_MAX_ADR = 2.0               # draw on liquidity must be within 2x ADR [guess]
ADR_DAYS = 10
SMT_LOOKBACK_BARS = 24           # 2 hours of M5 bars

# News: high-impact events for these currencies are flagged on alerts
NEWS_CURRENCIES = {"USD", "EUR", "GBP"}
NEWS_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_WINDOW_MIN = 60

# Daily briefing sent once per weekday at/after this NY time
BRIEFING_AT = "01:30"

# Grading
RISK_USD = 25.0                  # 0.5% of the $5k account
MIN_TARGET = {"EURUSD": 0.0010, "GBPUSD": 0.0010, "XAUUSD": 5.0}   # target 1 at least 10 pips / $5 away [guess]
# Backtest Oct-Dec 2026 (7 weeks, 3 markets): score 2-3 lost, score 4+ won. Small sample, re-check monthly.
SCORE_A = 4                      # confluences needed for an A (all hard rules must pass too)
SCORE_A_PLUS = 5
UNSCORED = ("Unicorn",)          # shown on alerts but not counted: no edge in the backtest yet
SEND_GRADES = ("A+", "A")
SEND_WATCHES = False             # 'possible model forming' sweep watches (cut by Lucas 18 Dec)
SEND_ICT_RESULTS = False         # 'Result:' follow-ups for ICT alerts (still tracked for the journal)
PAPER_SEND = ("XAUUSD",)          # tested signals sent for these markets; EUR/GBP tracked silently
SEND_RISKY = False               # short warning for setups that look good but break 1-2 rules

# Extra-aware sessions (New York time): check every 3 minutes, also send B-grade setups and every
# qualifying sweep, no cap on risky warnings. Lucas asked for this for NY AM on 16 Dec 2026.
EXTRA_SESSIONS = [("2026-12-16 06:55", "2026-12-16 11:05")]
LOOP_SECONDS = 180
CLOSE_OFFSET_S = 20   # loops wake 20 s after every 5-min candle close (signals only form on closes)
# 3-minute loops (NY time). London loop runs to 07:00 so S4 signals between the sessions aren't missed.
# About 600 Twelve Data credits a day (limit 800).
LOOP_WINDOWS = {"London": ("02:00", "07:00"), "NY AM": ("07:00", "11:00")}
KILLZONE_LOOP = True            # True once killzone.yml runs a 3-minute loop through each killzone (public repo)

# Free phone alerts ("Jarvis calls you"): a Telegram voice call via CallMeBot reads the alert aloud.
# Turned on only by the CALLMEBOT_USER GitHub secret (the repo is public: no usernames or phone numbers here).
CALL_ON_SIGNAL = True  # ring on each new PAPER signal (S1-S4)

# Trading dates (17:00 NY rollover) with no real market: thin holiday quotes made a fake S2 gold signal on 25 Dec 2026.
MARKET_HOLIDAYS = ("12-25", "01-01")
