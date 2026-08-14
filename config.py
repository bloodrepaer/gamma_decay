from pathlib import Path

# ============ PATHS ============
DATA_DIR = Path(r"C:\Users\JASH\NIFTY_OPTION\vix_data\HISTORY_SENSEX\HISTORY_SENSEX")
# ⬆️ your actual path
OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============ DATE FILTERS ============
START_DATE = "2024-04-01"           # OI data reliably starts here
END_DATE = "2026-12-31"

# ============ MARKET PARAMS ============
CONTRACT_MULTIPLIER = 10
RISK_FREE_RATE = 0.065
TRADING_DAYS_PER_YEAR = 252
MINUTES_PER_TRADING_DAY = 375
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30

# ============ DATA FILTERS ============
STRIKE_PCT_FILTER = 0.02
MIN_OI = 100
MIN_IV = 0.01
MAX_IV = 3.0
# In config.py
MIN_STRIKES_PER_TS = 10

# ============ REGIME PARAMS ============
AUTOCORR_WINDOW = 30
AUTOCORR_WINDOWS_ROBUST = [15, 30, 60]
VOL_WINDOW = 30

# ============ PARQUET ENGINE ============
PARQUET_ENGINE = 'fastparquet'