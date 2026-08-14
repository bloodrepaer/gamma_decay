"""
Stage 1: Compute Black-Scholes gamma for each option contract at each timestamp.

Uses the standard Black-Scholes formula:
    gamma = phi(d1) / (S * sigma * sqrt(T))
    
where:
    d1 = (ln(S/K) + (r + sigma^2/2) * T) / (sigma * sqrt(T))
    phi = standard normal PDF
    
Note: Gamma is identical for calls and puts at the same K, T, IV.
We compute separately using CE_IV and PE_IV to account for the IV skew.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from config import RISK_FREE_RATE


def bs_gamma(S: np.ndarray, K: np.ndarray, T: np.ndarray, 
             sigma: np.ndarray, r: float = RISK_FREE_RATE) -> np.ndarray:
    """Black-Scholes gamma for European options.
    
    Args:
        S: Spot price(s)
        K: Strike price(s)
        T: Time to expiry in years
        sigma: Implied volatility (decimal, not %)
        r: Risk-free rate (decimal)
    
    Returns:
        Gamma values (same shape as inputs)
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
        gamma = norm.pdf(d1) / (S * sigma * sqrt_T)
    
    # Handle edge cases (T→0, sigma→0, etc.)
    gamma = np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0)
    return gamma


def compute_greeks(df: pd.DataFrame, gamma_cap_quantile: float = 0.999) -> pd.DataFrame:
    """Add CE_gamma and PE_gamma columns using BS formula.
    
    Args:
        df: DataFrame with Spot, Strike, T, CE_IV, PE_IV columns
        gamma_cap_quantile: Quantile above which gamma is capped (to handle
                            explosions in final minutes of expiry)
    """
    print("=" * 60)
    print("STAGE 1: COMPUTE GREEKS")
    print("=" * 60)
    
    S = df['Spot'].values
    K = df['Strike'].values
    T = df['T'].values
    
    df['CE_gamma'] = bs_gamma(S, K, T, df['CE_IV'].values)
    df['PE_gamma'] = bs_gamma(S, K, T, df['PE_IV'].values)
    
    # Cap extreme gamma values (last few minutes of expiry cause explosions)
    # We use quantile-based capping to preserve most of the distribution
    ce_cap = df['CE_gamma'].quantile(gamma_cap_quantile)
    pe_cap = df['PE_gamma'].quantile(gamma_cap_quantile)
    gamma_cap = max(ce_cap, pe_cap) * 3  # 3x the 99.9th percentile
    
    n_capped = ((df['CE_gamma'] > gamma_cap) | (df['PE_gamma'] > gamma_cap)).sum()
    df['CE_gamma'] = df['CE_gamma'].clip(upper=gamma_cap)
    df['PE_gamma'] = df['PE_gamma'].clip(upper=gamma_cap)
    
    print(f"  Gamma cap applied at: {gamma_cap:.6f}")
    print(f"  Rows capped: {n_capped:,} ({100*n_capped/len(df):.3f}%)")
    print(f"\n  CE_gamma stats:")
    print(f"    Mean : {df['CE_gamma'].mean():.6f}")
    print(f"    Median: {df['CE_gamma'].median():.6f}")
    print(f"    Max  : {df['CE_gamma'].max():.6f}")
    print(f"\n  PE_gamma stats:")
    print(f"    Mean : {df['PE_gamma'].mean():.6f}")
    print(f"    Median: {df['PE_gamma'].median():.6f}")
    print(f"    Max  : {df['PE_gamma'].max():.6f}")
    print(f"\n✓ Stage 1 complete")
    
    return df


if __name__ == "__main__":
    from stage0_load import run_stage0
    
    df = run_stage0()
    df = compute_greeks(df)
    
    print("\n" + "=" * 60)
    print("GAMMA SANITY CHECKS")
    print("=" * 60)
    
    # Sanity 1: ATM gamma should be highest
    print("\n1. Gamma by moneyness (should peak near ATM):")
    df['moneyness_bin'] = pd.cut(
        df['strike_pct'], 
        bins=[-0.02, -0.01, -0.005, 0.005, 0.01, 0.02],
        labels=['-2 to -1%', '-1 to -0.5%', 'ATM (±0.5%)', '+0.5 to +1%', '+1 to +2%']
    )
    print(df.groupby('moneyness_bin', observed=True)[['CE_gamma', 'PE_gamma']].mean())
    
    # Sanity 2: Gamma should be higher closer to expiry
    print("\n2. Mean ATM gamma by days-to-expiry (should DECREASE as T increases):")
    atm = df[df['strike_pct'].abs() <= 0.003].copy()
    print(atm.groupby('days_to_expiry')[['CE_gamma', 'PE_gamma']].mean())
    
    # Sanity 3: CE and PE gamma should be very close (same formula)
    print("\n3. Correlation between CE_gamma and PE_gamma (should be ~1):")
    corr = df[['CE_gamma', 'PE_gamma']].corr().iloc[0, 1]
    print(f"   Correlation: {corr:.4f}")
    
    # Sanity 4: Sample of a single timestamp
    print("\n4. Sample gamma profile for one timestamp:")
    sample_ts = df['timestamp'].sample(1).iloc[0]
    sample = df[df['timestamp'] == sample_ts].sort_values('Strike')
    print(f"   Timestamp: {sample_ts}")
    print(f"   Spot: {sample['Spot'].iloc[0]:.2f}")
    print(sample[['Strike', 'CE_IV', 'CE_gamma', 'PE_IV', 'PE_gamma']].to_string(index=False))