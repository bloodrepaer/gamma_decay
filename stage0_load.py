"""
Stage 0: Load, validate, and clean SENSEX options data.

- Loads parquet files recursively from year/week subfolders
- Filters to date range with reliable OI data (April 2024 onwards)
- Applies quality filters (strike range, OI threshold, IV bounds)
- Assigns expiry dates using verified BSE schedule
- Computes time-to-expiry (T) in years for Black-Scholes
"""

import pandas as pd
import numpy as np
from pathlib import Path
from config import (
    DATA_DIR, MIN_OI, MIN_IV, MAX_IV, STRIKE_PCT_FILTER,
    START_DATE, END_DATE, PARQUET_ENGINE,
    MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE,
)


# =================================================================
# SENSEX EXPIRY SCHEDULE (verified from BSE announcements)
# Weekday numbers: Mon=0, Tue=1, Wed=2, Thu=3, Fri=4
# =================================================================
EXPIRY_SCHEDULE = [
    ('2023-05-15', '2024-12-31', 4),   # Friday
    ('2025-01-01', '2025-08-31', 1),   # Tuesday
    ('2025-09-01', '2030-12-31', 3),   # Thursday
]


REQUIRED_COLS = [
    'timestamp', 'Ticker', 'Strike', 'Spot',
    'CE_Close', 'CE_IV', 'CE_Volume', 'CE_OI',
    'PE_Close', 'PE_IV', 'PE_Volume', 'PE_OI'
]


# =================================================================
# EXPIRY DATE HELPERS
# =================================================================
def get_expiry_weekday(date) -> int:
    """Return the expiry weekday number (Mon=0 ... Sun=6) for a given date."""
    date = pd.Timestamp(date)
    for start, end, weekday in EXPIRY_SCHEDULE:
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return weekday
    return None


def compute_expiry_date(current_date) -> pd.Timestamp:
    """Given a date, return the expiry date of the current weekly contract.
    
    Rule: The expiry is the next occurrence of the applicable expiry weekday
    on or after the current date.
    
    Example:
        Monday 2024-04-01 with Friday expiry → 2024-04-05
        Friday 2024-04-05 with Friday expiry → 2024-04-05 (same day)
    """
    current_date = pd.Timestamp(current_date)
    expiry_weekday = get_expiry_weekday(current_date)
    
    if expiry_weekday is None:
        return pd.NaT
    
    days_ahead = (expiry_weekday - current_date.weekday()) % 7
    expiry = current_date + pd.Timedelta(days=days_ahead)
    return expiry


# =================================================================
# LOAD FILES
# =================================================================
def load_all_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load all parquet files recursively from year/week subfolders."""
    files = sorted(data_dir.rglob("*.parquet"))
    
    if len(files) == 0:
        raise FileNotFoundError(
            f"No parquet files found in {data_dir}. Check path."
        )
    
    year_folders = [d for d in data_dir.iterdir() if d.is_dir()]
    print(f"Found {len(files)} parquet files across {len(year_folders)} year folders")
    for yf in sorted(year_folders):
        n = len(list(yf.rglob("*.parquet")))
        print(f"  {yf.name}: {n} files")
    
    # Filter to configured date range using folder year
    start_year = int(START_DATE[:4])
    end_year = int(END_DATE[:4])
    files_filtered = [
        f for f in files 
        if start_year <= int(f.parent.parent.name) <= end_year
    ]
    print(f"\nAfter year filter ({start_year}-{end_year}): {len(files_filtered)} files")

    dfs = []
    failed = []
    for i, f in enumerate(files_filtered):
        try:
            df = pd.read_parquet(f, engine=PARQUET_ENGINE)
            df['source_file'] = f.name
            df['source_year'] = f.parent.parent.name
            df['source_week'] = f.parent.name
            dfs.append(df)
        except Exception as e:
            failed.append((f.name, str(e)))
        
        if (i + 1) % 25 == 0:
            print(f"  Loaded {i+1}/{len(files_filtered)} files...")
    
    if failed:
        print(f"\n⚠️  Failed to load {len(failed)} files:")
        for name, err in failed[:5]:
            print(f"    {name}: {err[:80]}")

    master = pd.concat(dfs, ignore_index=True)
    print(f"\n✓ Loaded {len(master):,} raw rows from {len(dfs)} files")
    return master


# =================================================================
# VALIDATION
# =================================================================
def validate_schema(df: pd.DataFrame) -> None:
    """Check all required columns exist."""
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    print("✓ Schema valid")


# =================================================================
# CLEAN & FILTER
# =================================================================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply data quality filters and assign correct expiry dates."""
    initial = len(df)
    
    # Ensure datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.normalize()
    
    # Apply START_DATE and END_DATE filters at row level too
    df = df[
        (df['date'] >= pd.Timestamp(START_DATE)) &
        (df['date'] <= pd.Timestamp(END_DATE))
    ].copy()
    print(f"  After date range filter: {len(df):,} rows")

    # IV conversion: 10-15 median means % form, convert to decimal
    if df['CE_IV'].median() > 5:
        df['CE_IV'] = df['CE_IV'] / 100
        df['PE_IV'] = df['PE_IV'] / 100
        print("  Converted IV from % to decimal")

    # Clip IV to sensible range
    df['CE_IV'] = df['CE_IV'].clip(MIN_IV, MAX_IV)
    df['PE_IV'] = df['PE_IV'].clip(MIN_IV, MAX_IV)

    # Strike filter: keep only near-ATM strikes
    df['strike_pct'] = (df['Strike'] - df['Spot']) / df['Spot']
    df = df[df['strike_pct'].abs() <= STRIKE_PCT_FILTER].copy()
    print(f"  After strike filter (±{STRIKE_PCT_FILTER*100:.0f}%): {len(df):,} rows")

    # OI filter: require BOTH sides to be liquid
    df = df[(df['CE_OI'] >= MIN_OI) & (df['PE_OI'] >= MIN_OI)].copy()
    print(f"  After OI filter (min {MIN_OI}): {len(df):,} rows")

    # Drop rows with missing critical data
    df = df.dropna(subset=['Spot', 'Strike', 'CE_IV', 'PE_IV']).copy()
    
    # Drop zero-IV rows (illiquid quotes)
    df = df[(df['CE_IV'] > MIN_IV) & (df['PE_IV'] > MIN_IV)].copy()
    
    # ============ EXPIRY DATE ASSIGNMENT ============
    print("  Assigning expiry dates using BSE official schedule...")
    unique_dates = df['date'].unique()
    date_to_expiry = {d: compute_expiry_date(d) for d in unique_dates}
    df['expiry_date'] = df['date'].map(date_to_expiry)
    
    # Drop rows outside valid expiry schedule
    df = df.dropna(subset=['expiry_date']).copy()
    
    # Mark expiry day
    df['is_expiry_day'] = df['date'] == df['expiry_date']
    
    # Days to expiry (calendar days)
    df['days_to_expiry'] = (df['expiry_date'] - df['date']).dt.days

    final = len(df)
    print(f"\n  Cleaned: {initial:,} → {final:,} rows ({100*final/initial:.1f}% retained)")
    
    # Expiry diagnostics
    n_expiry = df[df['is_expiry_day']]['date'].nunique()
    n_total = df['date'].nunique()
    print(f"  Total unique dates: {n_total}")
    print(f"  Expiry days: {n_expiry}")
    print(f"  Non-expiry days: {n_total - n_expiry}")
    
    expiry_only = df[df['is_expiry_day']].drop_duplicates('date')
    print(f"\n  Expiry weekday distribution:")
    print(expiry_only['date'].dt.day_name().value_counts().to_string())
    
    return df


# =================================================================
# TIME TO EXPIRY
# =================================================================
def add_time_to_expiry(df: pd.DataFrame) -> pd.DataFrame:
    """Compute T (time to expiry in years) using calendar time.
    
    T = seconds from current timestamp to expiry_date 15:30 IST,
        divided by seconds in a year (365.25 days).
    
    This is the Black-Scholes standard convention.
    """
    expiry_moment = df['expiry_date'] + pd.Timedelta(
        hours=MARKET_CLOSE_HOUR, minutes=MARKET_CLOSE_MINUTE
    )
    time_remaining_seconds = (expiry_moment - df['timestamp']).dt.total_seconds()
    df['T'] = time_remaining_seconds / (365.25 * 24 * 3600)
    
    # Floor at 1 minute to avoid divide-by-zero at exact expiry
    df['T'] = df['T'].clip(lower=1 / (365.25 * 24 * 60))
    
    return df


# =================================================================
# MASTER RUNNER
# =================================================================
def run_stage0(data_dir: Path = DATA_DIR, save: bool = False) -> pd.DataFrame:
    """Run the complete Stage 0 pipeline."""
    print("=" * 60)
    print("STAGE 0: LOAD & CLEAN DATA")
    print("=" * 60)
    
    df = load_all_data(data_dir)
    validate_schema(df)
    df = clean_data(df)
    df = add_time_to_expiry(df)
    
    print(f"\n✓ Stage 0 complete: {len(df):,} rows, "
          f"{df['date'].nunique()} unique sessions")
    
    if save:
        from config import OUTPUT_DIR
        out_path = OUTPUT_DIR / "stage0_cleaned.parquet"
        df.to_parquet(out_path, engine=PARQUET_ENGINE, index=False)
        print(f"✓ Saved to {out_path}")
    
    return df


# =================================================================
# VERIFICATION (when run standalone)
# =================================================================
if __name__ == "__main__":
    df = run_stage0(save=False)
    
    print("\n" + "=" * 60)
    print("EXPIRY MAPPING VERIFICATION")
    print("=" * 60)
    
    # Weekday transitions by year
    expiry_days = df[df['is_expiry_day']][['date']].drop_duplicates().sort_values('date')
    expiry_days['weekday'] = expiry_days['date'].dt.day_name()
    expiry_days['year'] = expiry_days['date'].dt.year
    
    print("\nExpiry weekday counts by year:")
    print(pd.crosstab(expiry_days['year'], expiry_days['weekday'], margins=True))
    
    print("\nFirst 5 expiry days:")
    print(expiry_days.head().to_string(index=False))
    
    print("\nLast 5 expiry days:")
    print(expiry_days.tail().to_string(index=False))
    
    # T sanity checks
    print("\n" + "=" * 60)
    print("T SANITY CHECKS")
    print("=" * 60)
    
    # Check 1: T on expiry day morning (should be ~6-7 hours in years)
    first_expiry = expiry_days.iloc[0]['date']
    expiry_data = df[df['date'] == first_expiry]
    if len(expiry_data) > 0:
        morning_T = expiry_data.groupby('timestamp')['T'].first().iloc[0]
        eod_T = expiry_data.groupby('timestamp')['T'].first().iloc[-1]
        print(f"\nExpiry day: {first_expiry.date()}")
        print(f"  T at open : {morning_T:.6f} yrs (~{morning_T*365.25*24:.2f} hours)")
        print(f"  T at close: {eod_T:.8f} yrs (~{eod_T*365.25*24*60:.2f} minutes)")
    
    # Check 2: T on Monday leading to Friday expiry
    friday_expiries = expiry_days[expiry_days['weekday'] == 'Friday']['date'].tolist()
    if friday_expiries:
        mon_before = friday_expiries[0] - pd.Timedelta(days=4)
        mon_data = df[df['date'] == mon_before]
        if len(mon_data) > 0:
            morning_T = mon_data.groupby('timestamp')['T'].first().iloc[0]
            print(f"\nMonday {mon_before.date()} → Friday {friday_expiries[0].date()}:")
            print(f"  T at open: {morning_T:.6f} yrs (~{morning_T*365.25:.2f} days)")
    
    # Check 3: T on Monday leading to Tuesday expiry (2025 regime)
    tues_expiries = expiry_days[expiry_days['weekday'] == 'Tuesday']['date'].tolist()
    if tues_expiries:
        mon_before = tues_expiries[0] - pd.Timedelta(days=1)
        mon_data = df[df['date'] == mon_before]
        if len(mon_data) > 0:
            morning_T = mon_data.groupby('timestamp')['T'].first().iloc[0]
            print(f"\nMonday {mon_before.date()} → Tuesday {tues_expiries[0].date()}:")
            print(f"  T at open: {morning_T:.6f} yrs (~{morning_T*365.25:.2f} days)")
    
    print("\n" + "=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    print(f"Total rows       : {len(df):,}")
    print(f"Total timestamps : {df['timestamp'].nunique():,}")
    print(f"Total dates      : {df['date'].nunique()}")
    print(f"Total expiry days: {df[df['is_expiry_day']]['date'].nunique()}")
    print(f"Date range       : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Strikes per timestamp (avg): {df.groupby('timestamp')['Strike'].nunique().mean():.1f}")