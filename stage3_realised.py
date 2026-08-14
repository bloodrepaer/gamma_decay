"""
Stage 3: Compute realized market behavior for each timestamp.

For each minute, we measure what the market ACTUALLY did (backward-looking):
    - Log returns
    - Rolling autocorrelation of returns (Buis et al.'s primary metric)
    - Rolling realized volatility (annualized)
    - Realized regime: mean-reverting (autocorr < 0) or trending (autocorr > 0)

This provides the "ground truth" that we test GEX predictions against.

Key methodological choices:
    - Log returns (standard, additive across time)
    - Autocorrelation window = 30 minutes (from config)
    - Rolling autocorrelation lag = 1 (adjacent minute returns)
    - Computed WITHIN each session (no cross-day contamination)
    - Also computed for 15 and 60 min windows for robustness checks
"""

import numpy as np
import pandas as pd
from config import AUTOCORR_WINDOW, AUTOCORR_WINDOWS_ROBUST, VOL_WINDOW


# =================================================================
# ROLLING METRICS
# =================================================================
def rolling_autocorr(series: pd.Series, window: int, lag: int = 1) -> pd.Series:
    """Compute rolling autocorrelation of a return series.
    
    For each timestamp t, computes the correlation between returns 
    and their 1-period lag over the past `window` minutes.
    
    Backward-looking: uses only data up to and including time t.
    """
    return series.rolling(window=window, min_periods=window).apply(
        lambda x: pd.Series(x).autocorr(lag=lag), raw=False
    )


def rolling_realized_vol(returns: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation of returns, annualized.
    
    Annualization uses 94,500 minutes per year (375 min/day × 252 days).
    """
    return returns.rolling(window=window, min_periods=window).std() * np.sqrt(94500)


# =================================================================
# PER-SESSION PROCESSING
# =================================================================
def compute_session_metrics(session_df: pd.DataFrame) -> pd.DataFrame:
    """Compute realized metrics for a single trading session.
    
    Processing per-session prevents overnight gaps from contaminating
    rolling statistics.
    """
    session_df = session_df.sort_values('timestamp').copy()
    
    # Log returns
    session_df['log_return'] = np.log(session_df['spot'] / session_df['spot'].shift(1))
    session_df['return_bps'] = session_df['log_return'] * 10000
    
    # Primary autocorrelation window
    session_df[f'autocorr_{AUTOCORR_WINDOW}'] = rolling_autocorr(
        session_df['log_return'], AUTOCORR_WINDOW
    )
    
    # Robustness windows
    for w in AUTOCORR_WINDOWS_ROBUST:
        if w != AUTOCORR_WINDOW:
            session_df[f'autocorr_{w}'] = rolling_autocorr(session_df['log_return'], w)
    
    # Rolling realized volatility (annualized)
    session_df[f'realized_vol_{VOL_WINDOW}'] = rolling_realized_vol(
        session_df['log_return'], VOL_WINDOW
    )
    
    return session_df


# =================================================================
# MAIN PIPELINE
# =================================================================
def compute_realized_regime(agg: pd.DataFrame) -> pd.DataFrame:
    """Compute realized returns, autocorrelation, volatility, and regime.
    
    Processes each session independently, then classifies each timestamp
    as mean-reverting or trending based on realized autocorrelation.
    """
    print("=" * 60)
    print("STAGE 3: REALIZED REGIME COMPUTATION")
    print("=" * 60)
    print(f"  Autocorrelation window (primary): {AUTOCORR_WINDOW} min")
    print(f"  Robustness windows              : {AUTOCORR_WINDOWS_ROBUST}")
    print(f"  Realized vol window             : {VOL_WINDOW} min")
    
    n_sessions = agg['date'].nunique()
    print(f"\n  Processing {n_sessions} sessions...")
    
    # Process each session independently
    processed = []
    for i, (date, session) in enumerate(agg.groupby('date', sort=True)):
        session_metrics = compute_session_metrics(session)
        processed.append(session_metrics)
        
        if (i + 1) % 100 == 0:
            print(f"    Processed {i + 1}/{n_sessions} sessions...")
    
    result = pd.concat(processed, ignore_index=True)
    result = result.sort_values('timestamp').reset_index(drop=True)
    
    # ---- Realized regime classification ----
    autocorr_col = f'autocorr_{AUTOCORR_WINDOW}'
    result['realized_regime'] = np.where(
        result[autocorr_col] < 0, 'mean_reverting',
        np.where(result[autocorr_col] > 0, 'trending', 'neutral')
    )
    
    # ---- Prediction correctness (NaN-safe) ----
    # Use np.where to natively support NaN (avoids dtype casting warnings)
    result['prediction_correct'] = np.where(
        result[autocorr_col].isna(),
        np.nan,
        (result['predicted_behavior'] == result['realized_regime']).astype(float)
    )
    
    _print_diagnostics(result)
    
    print(f"\n✓ Stage 3 complete")
    return result


# =================================================================
# DIAGNOSTICS
# =================================================================
def _print_diagnostics(df: pd.DataFrame) -> None:
    """Print summary of realized regime distribution and key hypothesis tests."""
    autocorr_col = f'autocorr_{AUTOCORR_WINDOW}'
    vol_col = f'realized_vol_{VOL_WINDOW}'
    
    valid = df.dropna(subset=[autocorr_col])
    n_valid = len(valid)
    n_total = len(df)
    
    print(f"\n  Rows with valid autocorr ({AUTOCORR_WINDOW}-min): "
          f"{n_valid:,} of {n_total:,} ({100*n_valid/n_total:.1f}%)")
    
    # ---- Autocorrelation distribution ----
    print(f"\n  Autocorrelation distribution:")
    print(f"    Mean  : {valid[autocorr_col].mean():+.4f}")
    print(f"    Median: {valid[autocorr_col].median():+.4f}")
    print(f"    Std   : {valid[autocorr_col].std():.4f}")
    
    mr_pct = 100 * (valid[autocorr_col] < 0).mean()
    tr_pct = 100 * (valid[autocorr_col] > 0).mean()
    print(f"\n  Realized regime distribution:")
    print(f"    Mean-reverting (autocorr<0): {mr_pct:>5.1f}%")
    print(f"    Trending       (autocorr>0): {tr_pct:>5.1f}%")
    
    # ---- Realized volatility ----
    print(f"\n  Realized volatility (annualized):")
    print(f"    Mean  : {valid[vol_col].mean():.2%}")
    print(f"    Median: {valid[vol_col].median():.2%}")
    
    # ---- KEY HYPOTHESIS TEST: Buis Direction ----
    print(f"\n  📊 KEY RESULT: Mean autocorrelation by GEX regime:")
    long_ac = valid[valid['gex_regime'] == 'long_gamma'][autocorr_col].mean()
    short_ac = valid[valid['gex_regime'] == 'short_gamma'][autocorr_col].mean()
    n_long = (valid['gex_regime'] == 'long_gamma').sum()
    n_short = (valid['gex_regime'] == 'short_gamma').sum()
    
    print(f"    long_gamma : {long_ac:+.4f} (n={n_long:,})")
    print(f"    short_gamma: {short_ac:+.4f} (n={n_short:,})")
    
    # Buis prediction: long_gamma should have MORE NEGATIVE autocorr than short_gamma
    # i.e., long_ac < short_ac
    diff = short_ac - long_ac
    print(f"\n    Buis et al. prediction: long_ac < short_ac (long γ dampens more)")
    print(f"    Observed difference (short - long): {diff:+.4f}")
    if diff > 0:
        print(f"    ✓ Direction MATCHES Buis et al.")
    else:
        print(f"    ✗ Direction OPPOSITE to Buis et al.")
        print(f"       (In SENSEX, short-γ shows stronger reversion than long-γ)")
    
    # ---- Prediction accuracy ----
    valid_pred = df.dropna(subset=['prediction_correct'])
    if len(valid_pred) > 0:
        accuracy = 100 * valid_pred['prediction_correct'].mean()
        print(f"\n  📊 Binary regime prediction accuracy:")
        print(f"    Overall: {accuracy:.1f}%")
        
        for regime in ['long_gamma', 'short_gamma']:
            sub = valid_pred[valid_pred['gex_regime'] == regime]
            if len(sub) > 0:
                acc = 100 * sub['prediction_correct'].mean()
                print(f"    When predicted {regime}: {acc:.1f}% (n={len(sub):,})")
        
        # Compare against base rate (natural mean-reversion frequency)
        base_rate = mr_pct
        print(f"\n    Base rate (natural mean-reversion frequency): {base_rate:.1f}%")
        if accuracy > base_rate + 3:
            print(f"    ✓ Accuracy beats base rate by {accuracy - base_rate:.1f} pts")
        else:
            print(f"    ⚠️  Accuracy is not meaningfully above base rate")
            print(f"       → Binary regime signal is weak; magnitude analysis likely more informative")


# =================================================================
# STANDALONE RUN
# =================================================================
if __name__ == "__main__":
    from config import OUTPUT_DIR, PARQUET_ENGINE
    
    # Load Stage 2 output
    print("Loading Stage 2 output...")
    agg = pd.read_parquet(OUTPUT_DIR / "stage2_gex.parquet", engine=PARQUET_ENGINE)
    print(f"Loaded {len(agg):,} timestamps\n")
    
    result = compute_realized_regime(agg)
    
    # ---- Save ----
    out_path = OUTPUT_DIR / "stage3_realized.parquet"
    result.to_parquet(out_path, engine=PARQUET_ENGINE, index=False)
    print(f"\n✓ Saved to {out_path}")
    
    # ---- Sample output ----
    print("\n" + "=" * 60)
    print("SAMPLE OUTPUT")
    print("=" * 60)
    display_cols = [
        'timestamp', 'spot', 'log_return',
        f'autocorr_{AUTOCORR_WINDOW}',
        f'realized_vol_{VOL_WINDOW}',
        'gex_regime', 'predicted_behavior',
        'realized_regime', 'prediction_correct'
    ]
    sample = result.dropna(subset=[f'autocorr_{AUTOCORR_WINDOW}']).head(10)
    print(sample[display_cols].to_string(index=False))