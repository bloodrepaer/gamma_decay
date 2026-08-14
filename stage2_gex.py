"""
Stage 2: Aggregate OI-weighted Gamma Exposure (GEX) per timestamp.

This is the core research metric. GEX measures the dollar-gamma exposure
that dealers must hedge, per 1% move in spot.

CONVENTION USED (SpotGamma / SqueezeMetrics standard):
    - Retail buys calls    → Dealer is short calls   → CE contribution is POSITIVE to GEX
    - Retail sells puts    → Dealer is long puts     → PE contribution is NEGATIVE to GEX
    
Wait, let me be precise about the sign logic:
    - The convention places CE contribution as POSITIVE and PE as NEGATIVE
    - This reflects the empirical observation that dealers, on aggregate, 
      end up net LONG call gamma and net SHORT put gamma
    - When net_GEX > 0 (long gamma):  dealer hedging DAMPENS moves → mean reversion
    - When net_GEX < 0 (short gamma): dealer hedging AMPLIFIES moves → trending

Formula per strike:
    CE_GEX = +CE_gamma × CE_OI × multiplier × S² × 0.01
    PE_GEX = -PE_gamma × PE_OI × multiplier × S² × 0.01
    
Aggregated to timestamp level:
    net_GEX(t) = Σ CE_GEX + Σ PE_GEX across all strikes at time t

Also computes:
    - max_gamma_strike: Strike with highest total (gamma × OI), pinning candidate
    - flip_point: Strike where cumulative signed GEX crosses zero
    - gamma_herfindahl: Concentration index [0=diffuse, 1=one strike dominates]
"""

import numpy as np
import pandas as pd
from config import CONTRACT_MULTIPLIER, MIN_STRIKES_PER_TS


# =================================================================
# PER-STRIKE GEX
# =================================================================
def compute_per_strike_gex(df: pd.DataFrame) -> pd.DataFrame:
    """Compute dollar-gamma per strike per timestamp using SpotGamma convention.
    
    CE contribution to GEX is POSITIVE (dealers net long call gamma).
    PE contribution to GEX is NEGATIVE (dealers net short put gamma).
    
    The dollar_scale = multiplier × S² × 0.01 converts share-gamma to the
    dollar change in dealer delta per 1% move in the underlying.
    """
    S = df['Spot'].values
    dollar_scale = CONTRACT_MULTIPLIER * S**2 * 0.01
    
    # SpotGamma convention: + for calls, - for puts
    df['CE_GEX'] = df['CE_gamma'].values * df['CE_OI'].values * dollar_scale
    df['PE_GEX'] = -df['PE_gamma'].values * df['PE_OI'].values * dollar_scale
    df['strike_GEX'] = df['CE_GEX'] + df['PE_GEX']
    
    # Total unsigned gamma exposure per strike (for pinning / max gamma)
    df['strike_total_gamma_oi'] = (
        df['CE_gamma'].values * df['CE_OI'].values +
        df['PE_gamma'].values * df['PE_OI'].values
    )
    
    return df


# =================================================================
# PER-GROUP HELPERS
# =================================================================
def compute_flip_point(strikes: np.ndarray, cum_gex: np.ndarray) -> float:
    """Find the strike where cumulative signed GEX crosses zero.
    
    This is the 'gamma flip point' — the theoretical strike level where
    dealer gamma changes sign. Uses linear interpolation between the
    two strikes that bracket the zero crossing.
    """
    signs = np.sign(cum_gex)
    # Find where sign changes (using diff on non-zero signs to avoid false crossings)
    nonzero = signs != 0
    if nonzero.sum() < 2:
        return np.nan
    
    sign_changes = np.where(np.diff(signs) != 0)[0]
    if len(sign_changes) == 0:
        return np.nan
    
    idx = sign_changes[0]
    if idx + 1 >= len(strikes):
        return float(strikes[idx])
    
    # Linear interpolation
    y0, y1 = cum_gex[idx], cum_gex[idx + 1]
    x0, x1 = strikes[idx], strikes[idx + 1]
    if y1 == y0:
        return float(x0)
    zero_cross = x0 - y0 * (x1 - x0) / (y1 - y0)
    return float(zero_cross)


def compute_herfindahl(gamma_values: np.ndarray) -> float:
    """Herfindahl-Hirschman index of gamma concentration.
    
    Returns value in [0, 1]:
        0 = perfectly diffuse (all strikes equal weight)
        1 = perfectly concentrated (one strike holds all gamma)
    """
    total = gamma_values.sum()
    if total <= 0:
        return 0.0
    shares = gamma_values / total
    return float((shares ** 2).sum())


def process_timestamp_group(group: pd.DataFrame) -> pd.Series:
    """Compute per-timestamp aggregates (herfindahl, flip, max gamma).
    
    Called via groupby.apply for the more complex per-group calculations.
    """
    sorted_g = group.sort_values('Strike')
    strikes = sorted_g['Strike'].values
    strike_gex = sorted_g['strike_GEX'].values
    total_gamma_oi = sorted_g['strike_total_gamma_oi'].values
    
    cum_gex = np.cumsum(strike_gex)
    
    return pd.Series({
        'flip_point': compute_flip_point(strikes, cum_gex),
        'gamma_herfindahl': compute_herfindahl(total_gamma_oi),
        'max_gamma_strike': int(strikes[np.argmax(total_gamma_oi)]) if len(strikes) > 0 else np.nan,
    })


# =================================================================
# MAIN AGGREGATION
# =================================================================
def aggregate_to_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse strike-level data to one row per timestamp."""
    print("=" * 60)
    print("STAGE 2: OI-WEIGHTED GEX AGGREGATION")
    print("=" * 60)
    
    df = compute_per_strike_gex(df)
    
    print(f"  Aggregating {len(df):,} strike-rows into timestamps...")
    
    # ---- Fast aggregations (vectorized) ----
    grouped = df.groupby('timestamp', sort=False)
    
    agg = pd.DataFrame({
        'spot': grouped['Spot'].first(),
        'net_gex': grouped['strike_GEX'].sum(),
        'ce_gex_sum': grouped['CE_GEX'].sum(),
        'pe_gex_sum': grouped['PE_GEX'].sum(),
        'total_gex_abs': grouped['strike_GEX'].apply(lambda x: x.abs().sum()),
        'total_ce_oi': grouped['CE_OI'].sum(),
        'total_pe_oi': grouped['PE_OI'].sum(),
        'total_ce_volume': grouped['CE_Volume'].sum(),
        'total_pe_volume': grouped['PE_Volume'].sum(),
        'n_strikes': grouped['Strike'].nunique(),
        'is_expiry_day': grouped['is_expiry_day'].first(),
        'days_to_expiry': grouped['days_to_expiry'].first(),
        'expiry_date': grouped['expiry_date'].first(),
    })
    
    # ---- Per-group calculations (flip, herfindahl, max gamma) ----
    print("  Computing flip points, Herfindahl index, max gamma strike...")
    per_group = grouped.apply(process_timestamp_group, include_groups=False)
    agg = agg.join(per_group)
    
    # ---- Derived fields ----
    agg['gex_regime'] = np.where(agg['net_gex'] > 0, 'long_gamma', 'short_gamma')
    agg['predicted_behavior'] = np.where(
        agg['net_gex'] > 0, 'mean_reverting', 'trending'
    )
    agg['dist_to_max_gamma'] = agg['spot'] - agg['max_gamma_strike']
    agg['dist_to_flip'] = agg['spot'] - agg['flip_point']
    
    # ---- Reset index and add date ----
    agg = agg.reset_index()
    agg['date'] = agg['timestamp'].dt.normalize()
    agg = agg.sort_values('timestamp').reset_index(drop=True)
    
    # ---- Filter out timestamps with too few strikes (noise) ----
    initial_ts = len(agg)
    agg = agg[agg['n_strikes'] >= MIN_STRIKES_PER_TS].copy()
    dropped = initial_ts - len(agg)
    if dropped > 0:
        print(f"  Dropped {dropped:,} timestamps with < {MIN_STRIKES_PER_TS} strikes "
              f"({100*dropped/initial_ts:.1f}%)")
    
    # ---- Diagnostics ----
    _print_diagnostics(agg)
    
    print(f"\n✓ Stage 2 complete")
    return agg


# =================================================================
# DIAGNOSTICS
# =================================================================
def _print_diagnostics(agg: pd.DataFrame) -> None:
    """Print summary statistics after aggregation."""
    print(f"\n  Timestamps aggregated: {len(agg):,}")
    print(f"  Sessions               : {agg['date'].nunique()}")
    print(f"  Expiry sessions        : {agg[agg['is_expiry_day']]['date'].nunique()}")
    
    print(f"\n  Net GEX distribution:")
    print(f"    Mean  : {agg['net_gex'].mean():>+12.2e}")
    print(f"    Median: {agg['net_gex'].median():>+12.2e}")
    print(f"    Std   : {agg['net_gex'].std():>+12.2e}")
    print(f"    Min   : {agg['net_gex'].min():>+12.2e}")
    print(f"    Max   : {agg['net_gex'].max():>+12.2e}")
    
    long_pct = 100 * (agg['net_gex'] > 0).mean()
    print(f"\n  Regime distribution:")
    print(f"    Long gamma  (net GEX > 0): {long_pct:>5.1f}%")
    print(f"    Short gamma (net GEX < 0): {100 - long_pct:>5.1f}%")
    
    if long_pct < 5 or long_pct > 95:
        print(f"    ⚠️  WARNING: Regime is extremely one-sided.")
        print(f"       Expected 30-70% long gamma. Sign convention may need review.")
    else:
        print(f"    ✓ Regime distribution looks healthy")
    
    print(f"\n  Herfindahl index (gamma concentration):")
    print(f"    Mean  : {agg['gamma_herfindahl'].mean():.3f}")
    print(f"    Median: {agg['gamma_herfindahl'].median():.3f}")
    
    print(f"\n  Max gamma strike distance to spot (points):")
    print(f"    Mean |dist|  : {agg['dist_to_max_gamma'].abs().mean():.1f}")
    print(f"    Median |dist|: {agg['dist_to_max_gamma'].abs().median():.1f}")
    
    valid_flip = agg.dropna(subset=['flip_point'])
    print(f"\n  Flip point statistics:")
    print(f"    Valid : {len(valid_flip):,} of {len(agg):,} "
          f"({100*len(valid_flip)/len(agg):.1f}%)")
    if len(valid_flip) > 0:
        print(f"    Mean |dist to spot|  : {valid_flip['dist_to_flip'].abs().mean():.1f}")
        print(f"    Median |dist to spot|: {valid_flip['dist_to_flip'].abs().median():.1f}")


# =================================================================
# STANDALONE RUN
# =================================================================
if __name__ == "__main__":
    from stage0_load import run_stage0
    from stage1_greeks import compute_greeks
    from config import OUTPUT_DIR, PARQUET_ENGINE
    
    df = run_stage0()
    df = compute_greeks(df)
    agg = aggregate_to_timestamp(df)
    
    # ---- Sample output ----
    print("\n" + "=" * 60)
    print("SAMPLE OUTPUT")
    print("=" * 60)
    display_cols = ['timestamp', 'spot', 'net_gex', 'max_gamma_strike',
                    'flip_point', 'gex_regime', 'gamma_herfindahl']
    print("\nFirst 5 rows:")
    print(agg[display_cols].head().to_string(index=False))
    print("\nLast 5 rows:")
    print(agg[display_cols].tail().to_string(index=False))
    
    # ---- Regime by expiry vs non-expiry ----
    print("\n" + "=" * 60)
    print("REGIME DISTRIBUTION: EXPIRY vs NON-EXPIRY")
    print("=" * 60)
    for is_exp in [True, False]:
        sub = agg[agg['is_expiry_day'] == is_exp]
        long_pct = 100 * (sub['net_gex'] > 0).mean()
        label = "EXPIRY    " if is_exp else "NON-EXPIRY"
        print(f"  {label}: {long_pct:>5.1f}% long gamma  (n={len(sub):,})")
    
    # ---- Regime by DTE ----
    print("\n  Long gamma % by days to expiry:")
    dte_regime = agg.groupby('days_to_expiry').apply(
        lambda x: 100 * (x['net_gex'] > 0).mean(),
        include_groups=False
    )
    for dte, pct in dte_regime.items():
        print(f"    DTE={dte}: {pct:>5.1f}%")
    
    # ---- Regime by year ----
    print("\n  Long gamma % by year:")
    agg['year'] = agg['timestamp'].dt.year
    year_regime = agg.groupby('year').apply(
        lambda x: 100 * (x['net_gex'] > 0).mean(),
        include_groups=False
    )
    for yr, pct in year_regime.items():
        print(f"    {yr}: {pct:>5.1f}%")
    
    # ---- Save ----
    out_path = OUTPUT_DIR / "stage2_gex.parquet"
    agg.to_parquet(out_path, engine=PARQUET_ENGINE, index=False)
    print(f"\n✓ Saved to {out_path}")