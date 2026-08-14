import pandas as pd
import numpy as np
from config import OUTPUT_DIR, PARQUET_ENGINE

result = pd.read_parquet(OUTPUT_DIR / "stage3_realized.parquet", engine=PARQUET_ENGINE)
valid = result.dropna(subset=['autocorr_30'])

# 1. Is bid-ask bounce dominating?
print("Distribution of log returns (should show near-zero, tight):")
print((valid['log_return'] * 10000).describe())  # in bps

# 2. Autocorr by |GEX| deciles
print("\n\nAutocorrelation by |Net GEX| decile:")
valid['gex_decile'] = pd.qcut(valid['net_gex'].abs(), 10, labels=False, duplicates='drop')
by_decile = valid.groupby('gex_decile').agg(
    mean_autocorr=('autocorr_30', 'mean'),
    median_gex_abs=('net_gex', lambda x: x.abs().median()),
    long_gamma_pct=('gex_regime', lambda x: (x == 'long_gamma').mean() * 100),
    n=('autocorr_30', 'count'),
)
print(by_decile.round(4))

# 3. Autocorr by GEX regime AND magnitude
print("\n\nAutocorr by regime and magnitude:")
valid['abs_gex_bin'] = pd.qcut(valid['net_gex'].abs(), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'], duplicates='drop')
pivot = valid.groupby(['abs_gex_bin', 'gex_regime'])['autocorr_30'].agg(['mean', 'count']).unstack()
print(pivot.round(4))

# 4. Different windows comparison
print("\n\nSame regime test with different windows:")
for w in [15, 30, 60]:
    col = f'autocorr_{w}'
    if col in valid.columns:
        long_ac = valid[valid['gex_regime'] == 'long_gamma'][col].mean()
        short_ac = valid[valid['gex_regime'] == 'short_gamma'][col].mean()
        print(f"  Window={w}min: long={long_ac:+.4f}, short={short_ac:+.4f}, diff={short_ac-long_ac:+.4f}")

# 5. Compare expiry vs non-expiry
print("\n\nAutocorr by regime, split by expiry:")
for is_exp, label in [(True, 'EXPIRY'), (False, 'NON-EXPIRY')]:
    sub = valid[valid['is_expiry_day'] == is_exp]
    for regime in ['long_gamma', 'short_gamma']:
        r_sub = sub[sub['gex_regime'] == regime]
        ac = r_sub['autocorr_30'].mean()
        print(f"  {label} {regime}: mean_ac = {ac:+.4f} (n={len(r_sub):,})")