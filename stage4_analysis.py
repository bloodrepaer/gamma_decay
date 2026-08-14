"""
Stage 4: Comprehensive analysis of GEX effects on realized market behavior.

Three integrated analyses:
    A. Dose-Response: Does |GEX| magnitude predict autocorrelation strength?
    B. Expiry Amplification: Is the effect stronger on/near expiry?
    C. Backtest: Can we translate the dose-response into a trading strategy?

Outputs:
    - Statistical tests (Spearman, Kendall, regression)
    - Summary tables (deciles, DTE breakdown, time-of-day)
    - Backtest metrics (Sharpe, hit rate, PnL curves)
    - Plots saved to output/figures/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
from config import OUTPUT_DIR, PARQUET_ENGINE, AUTOCORR_WINDOW

# Figure directory
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'


# =================================================================
# ANALYSIS A — DOSE-RESPONSE
# =================================================================
def analyze_dose_response(df: pd.DataFrame) -> dict:
    """Test whether |GEX| magnitude predicts autocorrelation strength.
    
    Hypothesis: Larger |Net GEX| → more negative autocorrelation → stronger mean reversion.
    """
    print("\n" + "=" * 60)
    print("ANALYSIS A: DOSE-RESPONSE (|GEX| → Mean Reversion)")
    print("=" * 60)
    
    autocorr_col = f'autocorr_{AUTOCORR_WINDOW}'
    valid = df.dropna(subset=[autocorr_col]).copy()
    valid['abs_gex'] = valid['net_gex'].abs()
    valid['log_abs_gex'] = np.log1p(valid['abs_gex'])
    
    # ---- Spearman rank correlation (robust, non-parametric) ----
    # We predict that HIGHER |GEX| → MORE NEGATIVE autocorr
    # So correlation between |GEX| and autocorr should be NEGATIVE
    rho_s, p_s = stats.spearmanr(valid['abs_gex'], valid[autocorr_col])
    rho_k, p_k = stats.kendalltau(valid['abs_gex'], valid[autocorr_col])
    
    print(f"\n  Rank correlation tests (|GEX| vs autocorrelation):")
    print(f"    Spearman ρ = {rho_s:+.4f}, p = {p_s:.2e}")
    print(f"    Kendall  τ = {rho_k:+.4f}, p = {p_k:.2e}")
    print(f"    Expected: negative (larger |GEX| → more reversion)")
    print(f"    Direction: {'✓ Confirms hypothesis' if rho_s < 0 else '✗ Opposite to hypothesis'}")
    
    # ---- Decile analysis ----
    valid['gex_decile'] = pd.qcut(valid['abs_gex'], 10, labels=range(1, 11))
    decile_summary = valid.groupby('gex_decile', observed=True).agg(
        mean_abs_gex=('abs_gex', 'mean'),
        median_abs_gex=('abs_gex', 'median'),
        mean_autocorr=(autocorr_col, 'mean'),
        median_autocorr=(autocorr_col, 'median'),
        std_autocorr=(autocorr_col, 'std'),
        n=(autocorr_col, 'count'),
    ).round(4)
    
    print(f"\n  Autocorrelation by |Net GEX| decile:")
    print(decile_summary.to_string())
    
    # ---- Effect size (top decile vs bottom decile) ----
    top = valid[valid['gex_decile'] == 10][autocorr_col]
    bot = valid[valid['gex_decile'] == 1][autocorr_col]
    t_stat, t_p = stats.ttest_ind(top, bot, equal_var=False)
    cohens_d = (top.mean() - bot.mean()) / np.sqrt((top.var() + bot.var()) / 2)
    
    print(f"\n  Effect size (Decile 10 vs Decile 1):")
    print(f"    Autocorr difference: {top.mean() - bot.mean():+.4f}")
    print(f"    Welch t-stat: {t_stat:.2f}, p = {t_p:.2e}")
    print(f"    Cohen's d: {cohens_d:+.3f} "
          f"({'small' if abs(cohens_d) < 0.5 else 'medium' if abs(cohens_d) < 0.8 else 'large'} effect)")
    
    # ---- Plot ----
    _plot_dose_response(decile_summary, rho_s, p_s)
    
    return {
        'spearman_rho': rho_s,
        'spearman_p': p_s,
        'kendall_tau': rho_k,
        'kendall_p': p_k,
        'cohens_d': cohens_d,
        'top_vs_bot_diff': top.mean() - bot.mean(),
        'decile_summary': decile_summary,
    }


def _plot_dose_response(decile_summary: pd.DataFrame, rho: float, p: float):
    """Bar chart of mean autocorrelation by |GEX| decile."""
    fig, ax = plt.subplots(figsize=(12, 6))
    deciles = decile_summary.index.astype(int)
    means = decile_summary['mean_autocorr'].values
    
    colors = ['#2ecc71' if m < 0 else '#e74c3c' for m in means]
    ax.bar(deciles, means, color=colors, edgecolor='black', alpha=0.8)
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xlabel('|Net GEX| Decile (1=smallest, 10=largest)', fontsize=12)
    ax.set_ylabel(f'Mean {AUTOCORR_WINDOW}-min Autocorrelation', fontsize=12)
    ax.set_title(f'Dose-Response: Larger |GEX| → Stronger Mean Reversion\n'
                 f'Spearman ρ = {rho:+.4f} (p = {p:.2e})', fontsize=13)
    ax.set_xticks(deciles)
    
    # Annotate bars
    for d, m in zip(deciles, means):
        ax.text(d, m, f'{m:+.3f}', ha='center',
                va='bottom' if m < 0 else 'top', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "A_dose_response.png")
    plt.close()
    print(f"    → Saved: {FIG_DIR / 'A_dose_response.png'}")


# =================================================================
# ANALYSIS B — EXPIRY AMPLIFICATION
# =================================================================
def analyze_expiry_effect(df: pd.DataFrame) -> dict:
    """Test whether the GEX → mean reversion effect strengthens near expiry."""
    print("\n" + "=" * 60)
    print("ANALYSIS B: EXPIRY AMPLIFICATION")
    print("=" * 60)
    
    autocorr_col = f'autocorr_{AUTOCORR_WINDOW}'
    valid = df.dropna(subset=[autocorr_col]).copy()
    
    # ---- Autocorrelation by DTE ----
    dte_summary = valid.groupby('days_to_expiry').agg(
        mean_autocorr=(autocorr_col, 'mean'),
        mean_abs_gex=('net_gex', lambda x: x.abs().mean()),
        n=(autocorr_col, 'count'),
    ).round(4)
    
    print(f"\n  Autocorrelation by days-to-expiry:")
    print(dte_summary.to_string())
    
    # ---- Expiry-day intraday pattern (time of day) ----
    valid['minute_of_day'] = (
        valid['timestamp'].dt.hour * 60 + valid['timestamp'].dt.minute
    )
    # Bin into 15-minute buckets
    valid['tod_bucket'] = (valid['minute_of_day'] // 15) * 15
    
    tod_expiry = valid[valid['is_expiry_day']].groupby('tod_bucket').agg(
        mean_autocorr=(autocorr_col, 'mean'),
        mean_abs_gex=('net_gex', lambda x: x.abs().mean()),
        n=(autocorr_col, 'count'),
    ).round(4)
    
    tod_nonexpiry = valid[~valid['is_expiry_day']].groupby('tod_bucket').agg(
        mean_autocorr=(autocorr_col, 'mean'),
        n=(autocorr_col, 'count'),
    ).round(4)
    
    # ---- Expiry vs non-expiry statistical test ----
    exp_ac = valid[valid['is_expiry_day']][autocorr_col].dropna()
    nonexp_ac = valid[~valid['is_expiry_day']][autocorr_col].dropna()
    u_stat, u_p = stats.mannwhitneyu(exp_ac, nonexp_ac, alternative='less')
    
    print(f"\n  Expiry vs Non-expiry autocorr (Mann-Whitney U):")
    print(f"    Expiry mean    : {exp_ac.mean():+.4f} (n={len(exp_ac):,})")
    print(f"    Non-expiry mean: {nonexp_ac.mean():+.4f} (n={len(nonexp_ac):,})")
    print(f"    U-stat = {u_stat:.0f}, p = {u_p:.2e}")
    print(f"    {'✓' if u_p < 0.001 else '✗'} Expiry shows significantly stronger reversion")
    
    # ---- Interaction: |GEX| × Expiry ----
    print(f"\n  |GEX| × Expiry interaction (mean autocorr):")
    valid['gex_quintile'] = pd.qcut(valid['net_gex'].abs(), 5, 
                                      labels=['Q1_low', 'Q2', 'Q3', 'Q4', 'Q5_high'])
    interaction = valid.groupby(['is_expiry_day', 'gex_quintile'], observed=True)[autocorr_col].mean().unstack()
    interaction.index = ['Non-expiry', 'Expiry']
    print(interaction.round(4).to_string())
    
    # ---- Plot ----
    _plot_expiry_effect(dte_summary, tod_expiry, tod_nonexpiry, interaction)
    
    return {
        'expiry_mean_ac': exp_ac.mean(),
        'nonexpiry_mean_ac': nonexp_ac.mean(),
        'amplification_ratio': exp_ac.mean() / nonexp_ac.mean() if nonexp_ac.mean() != 0 else np.nan,
        'mannwhitney_p': u_p,
        'dte_summary': dte_summary,
        'interaction': interaction,
    }


def _plot_expiry_effect(dte_summary, tod_expiry, tod_nonexpiry, interaction):
    """3-panel plot: DTE, time-of-day, interaction heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Panel 1: DTE
    ax = axes[0]
    ax.bar(dte_summary.index, dte_summary['mean_autocorr'], color='#3498db', 
           edgecolor='black', alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Days to Expiry')
    ax.set_ylabel(f'Mean {AUTOCORR_WINDOW}-min Autocorrelation')
    ax.set_title('Autocorrelation Strengthens Near Expiry')
    ax.invert_xaxis()  # DTE=0 on the right (expiry day)
    
    # Panel 2: Time of day on expiry vs non-expiry
    ax = axes[1]
    tod_expiry_hours = [t/60 for t in tod_expiry.index]
    tod_nonexpiry_hours = [t/60 for t in tod_nonexpiry.index]
    ax.plot(tod_expiry_hours, tod_expiry['mean_autocorr'], 
            'o-', color='#e74c3c', label='Expiry day', linewidth=2)
    ax.plot(tod_nonexpiry_hours, tod_nonexpiry['mean_autocorr'], 
            'o-', color='#3498db', label='Non-expiry', linewidth=2)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Time of Day (hours)')
    ax.set_ylabel(f'Mean {AUTOCORR_WINDOW}-min Autocorrelation')
    ax.set_title('Intraday Pattern: Expiry vs Non-Expiry')
    ax.legend()
    
    # Panel 3: Interaction heatmap
    ax = axes[2]
    sns.heatmap(interaction, annot=True, fmt='+.3f', cmap='RdYlGn_r', 
                center=0, ax=ax, cbar_kws={'label': 'Mean autocorrelation'})
    ax.set_title('|GEX| × Expiry Interaction')
    ax.set_xlabel('|Net GEX| Quintile')
    ax.set_ylabel('')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "B_expiry_effect.png")
    plt.close()
    print(f"    → Saved: {FIG_DIR / 'B_expiry_effect.png'}")


# =================================================================
# ANALYSIS C — BACKTEST
# =================================================================
def run_backtest(df: pd.DataFrame, 
                 gex_percentile: float = 80,
                 min_distance_pct: float = 0.001,
                 exit_after_min: int = 30) -> dict:
    """Simple mean-reversion backtest based on high-|GEX| signal.
    
    Strategy:
        When |Net GEX| is in top percentile (e.g., top 20%),
        AND spot is more than X% away from max_gamma_strike,
        enter a position FADING the deviation:
            - If spot > max_gamma_strike: SHORT
            - If spot < max_gamma_strike: LONG
        Exit after N minutes or at end-of-day.
    
    This tests the practical tradability of the dose-response finding.
    """
    print("\n" + "=" * 60)
    print("ANALYSIS C: BACKTEST")
    print("=" * 60)
    print(f"  Signal: |GEX| > {gex_percentile}th percentile")
    print(f"  Entry:  |spot - max_gamma_strike| > {min_distance_pct*100:.2f}%")
    print(f"  Exit:   {exit_after_min} min OR end of session")
    
    autocorr_col = f'autocorr_{AUTOCORR_WINDOW}'
    df = df.dropna(subset=[autocorr_col, 'max_gamma_strike']).copy()
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Signal 1: high |GEX|
    gex_threshold = df['net_gex'].abs().quantile(gex_percentile / 100)
    df['high_gex_signal'] = df['net_gex'].abs() >= gex_threshold
    
    # Signal 2: spot far from max gamma strike
    df['dist_pct'] = (df['spot'] - df['max_gamma_strike']) / df['max_gamma_strike']
    df['far_from_pin'] = df['dist_pct'].abs() >= min_distance_pct
    
    # Combined entry signal
    df['entry_signal'] = df['high_gex_signal'] & df['far_from_pin']
    
    # Trade direction: fade the move (short if above pin, long if below)
    df['trade_direction'] = -np.sign(df['dist_pct'])  # -1 short, +1 long
    
    print(f"\n  |GEX| threshold: {gex_threshold:.2e}")
    print(f"  Entry signals: {df['entry_signal'].sum():,} of {len(df):,} bars "
          f"({100*df['entry_signal'].mean():.2f}%)")
    
    # ---- Simulate trades ----
    trades = []
    for date, session in df.groupby('date'):
        session = session.reset_index(drop=True)
        entries = session[session['entry_signal']].index.tolist()
        
        in_position = False
        current_trade = None
        
        for i in range(len(session)):
            row = session.iloc[i]
            
            if in_position:
                # Check exit conditions
                mins_held = (row['timestamp'] - current_trade['entry_time']).total_seconds() / 60
                is_last_bar = (i == len(session) - 1)
                
                if mins_held >= exit_after_min or is_last_bar:
                    exit_price = row['spot']
                    pnl = current_trade['direction'] * (exit_price - current_trade['entry_price'])
                    trades.append({
                        'date': date,
                        'entry_time': current_trade['entry_time'],
                        'exit_time': row['timestamp'],
                        'direction': current_trade['direction'],
                        'entry_price': current_trade['entry_price'],
                        'exit_price': exit_price,
                        'pnl': pnl,
                        'pnl_pct': pnl / current_trade['entry_price'],
                        'gex_at_entry': current_trade['gex'],
                        'dist_pct_at_entry': current_trade['dist_pct'],
                        'mins_held': mins_held,
                        'is_expiry_day': row['is_expiry_day'],
                    })
                    in_position = False
                    current_trade = None
            
            if not in_position and i in entries:
                current_trade = {
                    'entry_time': row['timestamp'],
                    'entry_price': row['spot'],
                    'direction': row['trade_direction'],
                    'gex': row['net_gex'],
                    'dist_pct': row['dist_pct'],
                }
                in_position = True
    
    trades_df = pd.DataFrame(trades)
    
    if len(trades_df) == 0:
        print("  ⚠️  No trades generated. Adjust thresholds.")
        return {'n_trades': 0}
    
    # ---- Compute stats ----
    stats_out = _compute_backtest_stats(trades_df)
    
    # ---- Plot ----
    _plot_backtest(trades_df, stats_out)
    
    return stats_out


def _compute_backtest_stats(trades: pd.DataFrame) -> dict:
    """Compute backtest performance metrics."""
    n = len(trades)
    win_rate = (trades['pnl'] > 0).mean()
    avg_pnl = trades['pnl'].mean()
    avg_pnl_pct = trades['pnl_pct'].mean()
    total_pnl = trades['pnl'].sum()
    
    # Sharpe based on per-trade returns (annualized for expiry frequency ~weekly)
    # Assume ~200 trades per year as a rough scale
    if trades['pnl_pct'].std() > 0:
        sharpe = (trades['pnl_pct'].mean() / trades['pnl_pct'].std()) * np.sqrt(200)
    else:
        sharpe = np.nan
    
    # Max drawdown from cumulative PnL curve
    cum = trades['pnl'].cumsum()
    running_max = cum.cummax()
    dd = cum - running_max
    max_dd = dd.min()
    
    print(f"\n  Backtest results:")
    print(f"    Total trades   : {n:,}")
    print(f"    Win rate       : {win_rate:.1%}")
    print(f"    Avg PnL/trade  : {avg_pnl:+.2f} pts ({avg_pnl_pct*100:+.4f}%)")
    print(f"    Total PnL      : {total_pnl:+.0f} pts")
    print(f"    Sharpe (annual): {sharpe:.2f}")
    print(f"    Max drawdown   : {max_dd:.0f} pts")
    
    # Split by expiry
    print(f"\n  Split by expiry day:")
    for is_exp, label in [(True, 'Expiry'), (False, 'Non-expiry')]:
        sub = trades[trades['is_expiry_day'] == is_exp]
        if len(sub) > 0:
            print(f"    {label:12s}: n={len(sub):>5,}  win={((sub['pnl']>0).mean()):.1%}  "
                  f"avg_pnl={sub['pnl'].mean():+.2f} pts")
    
    return {
        'n_trades': n,
        'win_rate': win_rate,
        'avg_pnl': avg_pnl,
        'total_pnl': total_pnl,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'trades': trades,
    }


def _plot_backtest(trades: pd.DataFrame, stats_out: dict):
    """Cumulative PnL curve and PnL distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Cumulative PnL
    ax = axes[0]
    trades_sorted = trades.sort_values('entry_time').reset_index(drop=True)
    ax.plot(trades_sorted['entry_time'], trades_sorted['pnl'].cumsum(), 
            color='#2ecc71', linewidth=2)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Trade Entry Time')
    ax.set_ylabel('Cumulative PnL (points)')
    ax.set_title(f"Cumulative PnL — Sharpe = {stats_out['sharpe']:.2f}, "
                 f"Win = {stats_out['win_rate']:.1%}")
    ax.grid(True, alpha=0.3)
    
    # PnL distribution
    ax = axes[1]
    ax.hist(trades['pnl'], bins=50, color='#3498db', edgecolor='black', alpha=0.8)
    ax.axvline(0, color='black', linewidth=1)
    ax.axvline(trades['pnl'].mean(), color='red', linewidth=2, 
               linestyle='--', label=f"Mean = {trades['pnl'].mean():+.1f}")
    ax.set_xlabel('PnL per Trade (points)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Trade PnL')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "C_backtest.png")
    plt.close()
    print(f"    → Saved: {FIG_DIR / 'C_backtest.png'}")


# =================================================================
# MAIN RUNNER
# =================================================================
def run_all_analyses(df: pd.DataFrame) -> dict:
    """Run all three analyses in sequence."""
    print("\n" + "=" * 60)
    print("STAGE 4: COMPREHENSIVE ANALYSIS")
    print("=" * 60)
    print(f"  Input: {len(df):,} timestamps across "
          f"{df['date'].nunique()} sessions")
    
    results = {}
    results['A_dose_response'] = analyze_dose_response(df)
    results['B_expiry_effect'] = analyze_expiry_effect(df)
    results['C_backtest'] = run_backtest(df)
    
    print("\n" + "=" * 60)
    print("STAGE 4 COMPLETE — SUMMARY")
    print("=" * 60)
    a = results['A_dose_response']
    b = results['B_expiry_effect']
    c = results['C_backtest']
    
    print(f"\n  Analysis A — Dose-Response:")
    print(f"    Spearman ρ = {a['spearman_rho']:+.4f} (p = {a['spearman_p']:.2e})")
    print(f"    Effect size (Cohen's d) = {a['cohens_d']:+.3f}")
    
    print(f"\n  Analysis B — Expiry Amplification:")
    print(f"    Expiry autocorr    = {b['expiry_mean_ac']:+.4f}")
    print(f"    Non-expiry autocorr = {b['nonexpiry_mean_ac']:+.4f}")
    print(f"    Amplification ratio = {b['amplification_ratio']:.2f}×")
    
    print(f"\n  Analysis C — Backtest:")
    if c.get('n_trades', 0) > 0:
        print(f"    Trades: {c['n_trades']:,}")
        print(f"    Win rate: {c['win_rate']:.1%}")
        print(f"    Sharpe: {c['sharpe']:.2f}")
    else:
        print("    No trades generated")
    
    return results


# =================================================================
# STANDALONE RUN
# =================================================================
if __name__ == "__main__":
    print("Loading Stage 3 output...")
    df = pd.read_parquet(OUTPUT_DIR / "stage3_realized.parquet", engine=PARQUET_ENGINE)
    print(f"Loaded {len(df):,} rows")
    
    results = run_all_analyses(df)
    
    # Save decile summary as CSV for reference
    a_summary = results['A_dose_response']['decile_summary']
    a_summary.to_csv(OUTPUT_DIR / "A_decile_summary.csv")
    
    b_dte = results['B_expiry_effect']['dte_summary']
    b_dte.to_csv(OUTPUT_DIR / "B_dte_summary.csv")
    
    if results['C_backtest'].get('n_trades', 0) > 0:
        results['C_backtest']['trades'].to_csv(OUTPUT_DIR / "C_trades.csv", index=False)
    
    print(f"\n✓ Summaries saved to {OUTPUT_DIR}")
    print(f"✓ Figures saved to {FIG_DIR}")