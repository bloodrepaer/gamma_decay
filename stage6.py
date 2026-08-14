"""
Stage 6: Generate the two missing figures for the paper.

Figure 4 — Robustness Battery Summary
Figure 5 — Structural Break Around September 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from config import OUTPUT_DIR, PARQUET_ENGINE

FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


# =================================================================
# FIGURE 4 — ROBUSTNESS BATTERY
# =================================================================
def figure_4_robustness_summary():
    """4-panel figure summarizing the robustness battery."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Figure 4 — Robustness Battery for the Dose-Response Effect',
                 fontsize=14, fontweight='bold')
    
    # ---- Panel A: Transaction cost sensitivity ----
    ax = axes[0, 0]
    costs = [0, 2, 5, 10, 15, 20]
    sharpes = [4.79, 4.27, 3.50, 2.22, 0.94, -0.35]
    win_rates = [63.4, 62.1, 61.2, 57.4, 51.4, 47.6]
    
    ax2 = ax.twinx()
    bars = ax.bar(costs, sharpes, color='#2ecc71', edgecolor='black', 
                   width=1.2, alpha=0.7, label='Sharpe')
    for b, s in zip(bars, sharpes):
        b.set_color('#2ecc71' if s > 0 else '#e74c3c')
    line = ax2.plot(costs, win_rates, 'o-', color='#e74c3c', 
                     linewidth=2, markersize=8, label='Win Rate (%)')
    
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.7, alpha=0.5)
    ax.set_xlabel('Round-Trip Transaction Cost (points)')
    ax.set_ylabel('Sharpe Ratio', color='#2ecc71')
    ax2.set_ylabel('Win Rate (%)', color='#e74c3c')
    ax.set_title('(A) Transaction Cost Sensitivity — Break-Even at ~15 pts')
    ax.tick_params(axis='y', labelcolor='#2ecc71')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')
    ax.grid(True, alpha=0.3)
    
    # Annotate values
    for c, s in zip(costs, sharpes):
        ax.text(c, s + 0.15, f'{s:.2f}', ha='center', fontsize=9, fontweight='bold')
    
    # ---- Panel B: Out-of-sample validation ----
    ax = axes[0, 1]
    categories = ['In-Sample\n(2024, n=144)', 'Out-of-Sample\n(2025+, n=184)']
    is_oos_sharpe = [5.11, 3.05]
    is_oos_win = [66.0, 59.8]
    is_oos_avg = [24.92, 10.25]
    
    x = np.arange(len(categories))
    width = 0.25
    
    ax.bar(x - width, is_oos_sharpe, width, label='Sharpe', 
           color='#3498db', edgecolor='black')
    ax.bar(x, [w/10 for w in is_oos_win], width, 
           label='Win Rate (÷10)', color='#e67e22', edgecolor='black')
    ax.bar(x + width, [a/10 for a in is_oos_avg], width, 
           label='Avg PnL (÷10)', color='#9b59b6', edgecolor='black')
    
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel('Metric Value')
    ax.set_title('(B) Out-of-Sample Persistence — 60% of IS Sharpe Preserved')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    for i, (s, w, a) in enumerate(zip(is_oos_sharpe, is_oos_win, is_oos_avg)):
        ax.text(i - width, s + 0.1, f'{s:.2f}', ha='center', fontsize=9, fontweight='bold')
        ax.text(i, w/10 + 0.1, f'{w:.1f}%', ha='center', fontsize=9, fontweight='bold')
        ax.text(i + width, a/10 + 0.1, f'{a:.1f}', ha='center', fontsize=9, fontweight='bold')
    
    # ---- Panel C: Random baseline comparison ----
    ax = axes[1, 0]
    labels = ['Real Signal\n(fade the move)', 'Random Baseline\n(mean of 10 seeds)']
    means = [4.79, -0.23]
    errors = [0, 0.85]
    colors = ['#2ecc71', '#95a5a6']
    
    bars = ax.bar(labels, means, yerr=errors, color=colors, edgecolor='black',
                    capsize=10, alpha=0.85, width=0.5)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('(C) Random Direction Baseline — Z = 5.89 (Real Edge Confirmed)')
    ax.grid(True, alpha=0.3)
    
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width()/2, m + 0.2 if m > 0 else m - 0.4,
                f'{m:+.2f}', ha='center', fontsize=11, fontweight='bold')
    
    # Add Z-score annotation
    ax.annotate('Z-score = +5.89\n(p < 10⁻⁸)', xy=(0, 4.79), xytext=(0.5, 3.5),
                fontsize=11, ha='center', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    
    # ---- Panel D: Parameter sensitivity ----
    ax = axes[1, 1]
    params = ['|GEX|\nthreshold', 'Lookback\nwindow', 'Hold\nduration', 'Move\nthreshold']
    cvs = [0.34, 0.25, 0.28, 0.34]
    mean_sharpes = [3.71, 3.95, 3.93, 3.35]
    
    x = np.arange(len(params))
    bars = ax.bar(x, cvs, color='#9b59b6', edgecolor='black', alpha=0.85)
    
    # Add reference line at 0.5 (heuristic for "robust")
    ax.axhline(0.5, color='red', linestyle='--', linewidth=1.5, 
               label='Robust threshold (CV < 0.5)')
    
    ax.set_xticks(x)
    ax.set_xticklabels(params)
    ax.set_ylabel('Coefficient of Variation (Sharpe)')
    ax.set_title('(D) Parameter Sensitivity — All CVs < 0.5 (Not Overfit)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for i, (cv, s) in enumerate(zip(cvs, mean_sharpes)):
        ax.text(i, cv + 0.02, f'CV={cv:.2f}\nμS={s:.2f}',
                ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    output_path = FIG_DIR / "Figure_4_robustness.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved Figure 4: {output_path}")


# =================================================================
# FIGURE 5 — STRUCTURAL BREAK
# =================================================================
def figure_5_structural_break(df: pd.DataFrame):
    """Structural break analysis around September 2025 SEBI standardization."""
    
    from config import AUTOCORR_WINDOW
    autocorr_col = f'autocorr_{AUTOCORR_WINDOW}'
    
    df = df.dropna(subset=[autocorr_col]).copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Regime labels
    def label_regime(d):
        if d < pd.Timestamp('2025-01-01'):
            return 'Fri (2024)'
        elif d < pd.Timestamp('2025-09-01'):
            return 'Tue (2025 H1)'
        else:
            return 'Thu (2025 H2+)'
    
    df['regime'] = df['date'].apply(label_regime)
    regime_order = ['Fri (2024)', 'Tue (2025 H1)', 'Thu (2025 H2+)']
    regime_colors = {'Fri (2024)': '#2ecc71', 
                     'Tue (2025 H1)': '#f39c12', 
                     'Thu (2025 H2+)': '#e74c3c'}
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Figure 5 — Structural Break Around SEBI Sept 2025 Standardization',
                 fontsize=14, fontweight='bold')
    
    # ---- Panel A: Weekly mean autocorr time series ----
    ax = axes[0, 0]
    weekly = df.set_index('timestamp').resample('W')[autocorr_col].mean().dropna()
    
    ax.plot(weekly.index, weekly.values, color='#34495e', linewidth=1.5, alpha=0.7)
    
    # Rolling 8-week average
    rolling = weekly.rolling(8, min_periods=4).mean()
    ax.plot(rolling.index, rolling.values, color='#e74c3c', linewidth=2.5, 
            label='8-week rolling avg')
    
    # Regime shading
    ax.axvspan(pd.Timestamp('2024-04-01'), pd.Timestamp('2024-12-31'),
               alpha=0.15, color='#2ecc71', label='Friday regime')
    ax.axvspan(pd.Timestamp('2025-01-01'), pd.Timestamp('2025-08-31'),
               alpha=0.15, color='#f39c12', label='Tuesday regime')
    ax.axvspan(pd.Timestamp('2025-09-01'), pd.Timestamp('2026-03-01'),
               alpha=0.15, color='#e74c3c', label='Thursday regime')
    
    # Vertical lines for regime changes
    ax.axvline(pd.Timestamp('2025-01-01'), color='black', linestyle=':', linewidth=1.5)
    ax.axvline(pd.Timestamp('2025-09-01'), color='black', linestyle='--', 
               linewidth=2, label='SEBI standardization')
    
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_xlabel('Date')
    ax.set_ylabel('Weekly Mean 30-min Autocorrelation')
    ax.set_title('(A) Weekly Mean Autocorrelation Over Time')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ---- Panel B: Signal strength (Sharpe) by regime ----
    ax = axes[0, 1]
    regimes = ['Fri (2024)', 'Tue (2025 H1)', 'Thu (2025 H2+)']
    sharpes = [7.08, 6.75, 1.85]
    win_rates = [69.7, 68.1, 56.1]
    n_trades = [109, 69, 139]
    
    x = np.arange(len(regimes))
    colors = [regime_colors[r] for r in regimes]
    bars = ax.bar(x, sharpes, color=colors, edgecolor='black', alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=15)
    ax.set_ylabel('Sharpe Ratio (gross, IS)')
    ax.set_title('(B) Signal Strength Collapses Post-Sept 2025')
    ax.axhline(1.0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.grid(True, alpha=0.3)
    
    for i, (s, w, n) in enumerate(zip(sharpes, win_rates, n_trades)):
        ax.text(i, s + 0.15, f'Sharpe = {s:.2f}\nWin = {w:.1f}%\nn = {n}',
                ha='center', fontsize=10, fontweight='bold')
    
    # ---- Panel C: Autocorrelation distribution by regime ----
    ax = axes[1, 0]
    for regime in regime_order:
        sub = df[df['regime'] == regime][autocorr_col]
        ax.hist(sub, bins=50, alpha=0.5, label=f'{regime} (n={len(sub):,})',
                color=regime_colors[regime], edgecolor='black', density=True)
    
    ax.axvline(0, color='black', linewidth=1)
    ax.set_xlabel('30-min Autocorrelation')
    ax.set_ylabel('Density')
    ax.set_title('(C) Autocorrelation Distribution by Regime')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ---- Panel D: Mean autocorr by |GEX| decile, split by regime ----
    ax = axes[1, 1]
    df['abs_gex'] = df['net_gex'].abs()
    df['gex_decile'] = pd.qcut(df['abs_gex'], 10, labels=range(1, 11))
    
    for regime in regime_order:
        sub = df[df['regime'] == regime]
        if len(sub) > 100:
            decile_means = sub.groupby('gex_decile', observed=True)[autocorr_col].mean()
            ax.plot(decile_means.index.astype(int), decile_means.values, 
                    'o-', color=regime_colors[regime], linewidth=2, 
                    markersize=8, label=regime)
    
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('|Net GEX| Decile')
    ax.set_ylabel('Mean 30-min Autocorrelation')
    ax.set_title('(D) Dose-Response by Regime — Effect Weaker Post-Sept 2025')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(1, 11))
    
    plt.tight_layout()
    output_path = FIG_DIR / "Figure_5_structural_break.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved Figure 5: {output_path}")


# =================================================================
# RUN BOTH
# =================================================================
if __name__ == "__main__":
    print("Loading Stage 3 output...")
    df = pd.read_parquet(OUTPUT_DIR / "stage3_realized.parquet", engine=PARQUET_ENGINE)
    print(f"Loaded {len(df):,} rows\n")
    
    print("Generating Figure 4 (Robustness Battery)...")
    figure_4_robustness_summary()
    
    print("\nGenerating Figure 5 (Structural Break)...")
    figure_5_structural_break(df)
    
    print("\n✓ All paper figures generated")