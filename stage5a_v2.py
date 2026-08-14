"""
Stage 5A: Redesigned backtest based on Analysis A/B insights.

KEY INSIGHT: The dose-response finding says large |GEX| → strong autocorrelation
             reversion. This means: when spot has just moved, it tends to reverse.
             
STRATEGY LOGIC:
    1. Wait until |GEX| is in top quintile (strong dealer positioning)
    2. Wait for a significant SHORT-TERM price move (last N minutes)
    3. Enter a fade of that move
    4. Exit quickly (short hold matching the autocorr timescale)
    5. Use tight stop-loss to cap the left tail

We test multiple parameter combinations to find where the effect is exploitable.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from config import OUTPUT_DIR, PARQUET_ENGINE

FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


# =================================================================
# STRATEGY SIMULATION
# =================================================================
def simulate_strategy(df: pd.DataFrame,
                       gex_percentile: float = 80,
                       lookback_min: int = 5,
                       move_threshold_pct: float = 0.001,
                       hold_min: int = 5,
                       stop_loss_pct: float = 0.002,
                       expiry_only: bool = False,
                       final_hours_only: bool = False) -> pd.DataFrame:
    """Fade-the-move strategy conditioned on high |GEX|.
    
    Entry:
        - |Net GEX| >= gex_percentile of full distribution
        - |Last-N-min return| >= move_threshold_pct
        - Optionally restricted to expiry days
        - Optionally restricted to final 1.5 hours of session
    
    Direction: FADE the recent move
        - If last N-min return > 0 (up move) → SHORT
        - If last N-min return < 0 (down move) → LONG
    
    Exit:
        - Stop loss: adverse move of stop_loss_pct
        - Time exit: hold_min minutes
        - End of session (no overnight)
    """
    df = df.dropna(subset=['spot']).copy().sort_values('timestamp').reset_index(drop=True)
    
    # Lookback return
    df['spot_lag_lookback'] = df.groupby('date')['spot'].shift(lookback_min)
    df['recent_return'] = np.log(df['spot'] / df['spot_lag_lookback'])
    
    # High GEX signal
    gex_threshold = df['net_gex'].abs().quantile(gex_percentile / 100)
    df['high_gex'] = df['net_gex'].abs() >= gex_threshold
    
    # Big recent move
    df['big_move'] = df['recent_return'].abs() >= move_threshold_pct
    
    # Time-of-day filter
    if final_hours_only:
        df['minute_of_day'] = df['timestamp'].dt.hour * 60 + df['timestamp'].dt.minute
        # Final 1.5 hours: 14:00 to 15:30 = minute 840 to 930
        df['is_final_hours'] = (df['minute_of_day'] >= 840) & (df['minute_of_day'] <= 930)
    else:
        df['is_final_hours'] = True
    
    # Expiry filter
    if expiry_only:
        df['expiry_ok'] = df['is_expiry_day']
    else:
        df['expiry_ok'] = True
    
    # Combined entry signal
    df['entry_signal'] = (
        df['high_gex'] & df['big_move'] & df['is_final_hours'] & df['expiry_ok']
    )
    
    # Trade direction: FADE the move
    df['trade_direction'] = -np.sign(df['recent_return'])
    
    # Simulate per session
    trades = []
    for date, session in df.groupby('date', sort=True):
        session = session.reset_index(drop=True)
        entries = session[session['entry_signal']].index.tolist()
        
        in_position = False
        current_trade = None
        
        for i in range(len(session)):
            row = session.iloc[i]
            
            if in_position:
                # Compute unrealized PnL
                unrealized = current_trade['direction'] * (row['spot'] - current_trade['entry_price'])
                unrealized_pct = unrealized / current_trade['entry_price']
                
                mins_held = i - current_trade['entry_idx']
                is_last_bar = (i == len(session) - 1)
                stop_hit = unrealized_pct <= -stop_loss_pct
                time_exit = mins_held >= hold_min
                
                if stop_hit or time_exit or is_last_bar:
                    exit_reason = 'stop' if stop_hit else ('time' if time_exit else 'eod')
                    trades.append({
                        'date': date,
                        'entry_time': current_trade['entry_time'],
                        'exit_time': row['timestamp'],
                        'direction': current_trade['direction'],
                        'entry_price': current_trade['entry_price'],
                        'exit_price': row['spot'],
                        'pnl': unrealized,
                        'pnl_pct': unrealized_pct,
                        'mins_held': mins_held,
                        'exit_reason': exit_reason,
                        'gex_at_entry': current_trade['gex'],
                        'recent_return_pct': current_trade['recent_return'],
                        'is_expiry_day': row['is_expiry_day'],
                    })
                    in_position = False
                    current_trade = None
            
            if not in_position and i in entries:
                current_trade = {
                    'entry_time': row['timestamp'],
                    'entry_idx': i,
                    'entry_price': row['spot'],
                    'direction': row['trade_direction'],
                    'gex': row['net_gex'],
                    'recent_return': row['recent_return'],
                }
                in_position = True
    
    return pd.DataFrame(trades)


# =================================================================
# METRICS
# =================================================================
def compute_metrics(trades: pd.DataFrame) -> dict:
    """Compute backtest performance metrics."""
    if len(trades) == 0:
        return {'n_trades': 0}
    
    n = len(trades)
    win_rate = (trades['pnl'] > 0).mean()
    avg_pnl = trades['pnl'].mean()
    total_pnl = trades['pnl'].sum()
    median_pnl = trades['pnl'].median()
    
    # Profit factor
    gross_profit = trades[trades['pnl'] > 0]['pnl'].sum()
    gross_loss = -trades[trades['pnl'] < 0]['pnl'].sum()
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    
    # Sharpe (assume ~200 trading opportunities per year for scaling)
    if trades['pnl_pct'].std() > 0:
        sharpe = (trades['pnl_pct'].mean() / trades['pnl_pct'].std()) * np.sqrt(200)
    else:
        sharpe = np.nan
    
    # Max drawdown
    cum = trades['pnl'].cumsum()
    running_max = cum.cummax()
    dd = cum - running_max
    max_dd = dd.min()
    
    return {
        'n_trades': n,
        'win_rate': win_rate,
        'avg_pnl': avg_pnl,
        'median_pnl': median_pnl,
        'total_pnl': total_pnl,
        'profit_factor': profit_factor,
        'sharpe': sharpe,
        'max_dd': max_dd,
    }


def print_metrics(name: str, m: dict):
    """Print backtest metrics."""
    if m['n_trades'] == 0:
        print(f"  {name}: NO TRADES")
        return
    
    print(f"\n  {name}:")
    print(f"    Trades       : {m['n_trades']:>6,}")
    print(f"    Win rate     : {m['win_rate']:>6.1%}")
    print(f"    Avg PnL/trade: {m['avg_pnl']:>+7.2f} pts")
    print(f"    Median PnL   : {m['median_pnl']:>+7.2f} pts")
    print(f"    Total PnL    : {m['total_pnl']:>+7.0f} pts")
    print(f"    Profit factor: {m['profit_factor']:>6.2f}")
    print(f"    Sharpe       : {m['sharpe']:>+6.2f}")
    print(f"    Max DD       : {m['max_dd']:>+7.0f} pts")


# =================================================================
# PARAMETER SWEEP
# =================================================================
def run_parameter_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Test multiple parameter combinations to find viable configurations."""
    print("=" * 60)
    print("PARAMETER SWEEP")
    print("=" * 60)
    
    configurations = [
        # (name, gex_pct, lookback, move_thr, hold, stop, expiry_only, final_hrs)
        ("Baseline (all bars)",         80, 5,  0.001, 5,  0.002, False, False),
        ("Tight stop",                  80, 5,  0.001, 5,  0.001, False, False),
        ("Longer lookback",             80, 10, 0.0015, 5, 0.002, False, False),
        ("Short hold",                  80, 5,  0.001, 3,  0.002, False, False),
        ("Very tight (aggressive)",     90, 5,  0.001, 3,  0.001, False, False),
        ("Expiry only",                 80, 5,  0.001, 5,  0.002, True,  False),
        ("Expiry + final hours",        80, 5,  0.001, 5,  0.002, True,  True),
        ("Expiry final hrs, tight",     80, 3,  0.0005, 3, 0.001, True,  True),
        ("Extreme GEX only",            95, 5,  0.001, 5,  0.002, False, False),
        ("Extreme GEX + expiry",        95, 5,  0.001, 5,  0.002, True,  False),
    ]
    
    results = []
    for cfg in configurations:
        name, gex_pct, lookback, move_thr, hold, stop, exp_only, final_hrs = cfg
        trades = simulate_strategy(
            df,
            gex_percentile=gex_pct,
            lookback_min=lookback,
            move_threshold_pct=move_thr,
            hold_min=hold,
            stop_loss_pct=stop,
            expiry_only=exp_only,
            final_hours_only=final_hrs,
        )
        m = compute_metrics(trades)
        m['config_name'] = name
        m['params'] = f"gex={gex_pct}%, lb={lookback}m, mv={move_thr:.4f}, hd={hold}m, st={stop:.4f}, exp={exp_only}, fh={final_hrs}"
        results.append(m)
        
        if m['n_trades'] > 0:
            print(f"\n  [{name}]")
            print(f"    n={m['n_trades']:>5,}  win={m['win_rate']:>5.1%}  "
                  f"avg_pnl={m['avg_pnl']:>+6.2f}  sharpe={m['sharpe']:>+5.2f}  "
                  f"pf={m['profit_factor']:.2f}")
        else:
            print(f"\n  [{name}] NO TRADES (thresholds too tight)")
    
    return pd.DataFrame(results)


# =================================================================
# DEEP DIVE ON BEST CONFIG
# =================================================================
def deep_dive_best(df: pd.DataFrame, sweep_results: pd.DataFrame) -> pd.DataFrame:
    """Take the best-Sharpe config and analyze in detail."""
    valid = sweep_results[sweep_results['n_trades'] > 20].copy()
    if len(valid) == 0:
        print("\n⚠️  No valid configurations with >20 trades")
        return pd.DataFrame()
    
    best_idx = valid['sharpe'].idxmax()
    best = valid.loc[best_idx]
    
    print("\n" + "=" * 60)
    print(f"DEEP DIVE: BEST CONFIGURATION")
    print("=" * 60)
    print(f"  Config: {best['config_name']}")
    print(f"  Params: {best['params']}")
    print_metrics("Overall", best.to_dict())
    
    # Parse params back and re-run to get trades
    parts = best['params']
    # Quick parse — extract values
    p = {}
    for part in parts.split(', '):
        k, v = part.split('=')
        if v.lower() in ['true', 'false']:
            p[k] = v.lower() == 'true'
        else:
            p[k] = float(v.rstrip('%m'))
    
    trades = simulate_strategy(
        df,
        gex_percentile=p['gex'],
        lookback_min=int(p['lb']),
        move_threshold_pct=p['mv'],
        hold_min=int(p['hd']),
        stop_loss_pct=p['st'],
        expiry_only=p['exp'],
        final_hours_only=p['fh'],
    )
    
    # Breakdowns
    print(f"\n  Breakdown by exit reason:")
    print(trades.groupby('exit_reason').agg(
        n=('pnl', 'count'),
        avg_pnl=('pnl', 'mean'),
        win_rate=('pnl', lambda x: (x > 0).mean())
    ).round(2))
    
    print(f"\n  Breakdown by year:")
    trades['year'] = pd.to_datetime(trades['entry_time']).dt.year
    print(trades.groupby('year').agg(
        n=('pnl', 'count'),
        avg_pnl=('pnl', 'mean'),
        total_pnl=('pnl', 'sum'),
        win_rate=('pnl', lambda x: (x > 0).mean())
    ).round(2))
    
    print(f"\n  Breakdown by expiry day:")
    print(trades.groupby('is_expiry_day').agg(
        n=('pnl', 'count'),
        avg_pnl=('pnl', 'mean'),
        total_pnl=('pnl', 'sum'),
        win_rate=('pnl', lambda x: (x > 0).mean())
    ).round(2))
    
    # Plot
    plot_backtest_results(trades, best['config_name'])
    
    return trades


def plot_backtest_results(trades: pd.DataFrame, config_name: str):
    """3-panel backtest visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    trades_sorted = trades.sort_values('entry_time').reset_index(drop=True)
    
    # Panel 1: Cumulative PnL
    ax = axes[0]
    ax.plot(trades_sorted['entry_time'], trades_sorted['pnl'].cumsum(),
            color='#2ecc71', linewidth=2)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Trade Entry Time')
    ax.set_ylabel('Cumulative PnL (points)')
    ax.set_title(f'Cumulative PnL — {config_name}')
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # Panel 2: PnL distribution
    ax = axes[1]
    ax.hist(trades['pnl'], bins=50, color='#3498db', edgecolor='black', alpha=0.8)
    ax.axvline(0, color='black', linewidth=1)
    ax.axvline(trades['pnl'].mean(), color='red', linewidth=2, linestyle='--',
               label=f"Mean = {trades['pnl'].mean():+.1f}")
    ax.set_xlabel('PnL per Trade (points)')
    ax.set_ylabel('Frequency')
    ax.set_title('PnL Distribution')
    ax.legend()
    
    # Panel 3: Win rate by |GEX| bin
    ax = axes[2]
    trades['gex_abs'] = trades['gex_at_entry'].abs()
    trades['gex_bin'] = pd.qcut(trades['gex_abs'], min(5, len(trades) // 20), 
                                  labels=False, duplicates='drop')
    by_bin = trades.groupby('gex_bin').agg(
        win_rate=('pnl', lambda x: (x > 0).mean()),
        avg_pnl=('pnl', 'mean'),
        n=('pnl', 'count')
    )
    ax.bar(by_bin.index, by_bin['win_rate'], color='#9b59b6', edgecolor='black')
    ax.axhline(0.5, color='red', linestyle='--', label='50% (random)')
    ax.set_xlabel('|GEX| bin (0=lowest, N=highest)')
    ax.set_ylabel('Win Rate')
    ax.set_title('Win Rate by |GEX| Level')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "backtest_v2_best.png")
    plt.close()
    print(f"\n  → Saved: {FIG_DIR / 'backtest_v2_best.png'}")


# =================================================================
# STANDALONE RUN
# =================================================================
if __name__ == "__main__":
    print("Loading Stage 3 output...")
    df = pd.read_parquet(OUTPUT_DIR / "stage3_realized.parquet", engine=PARQUET_ENGINE)
    print(f"Loaded {len(df):,} rows\n")
    
    sweep = run_parameter_sweep(df)
    
    print("\n" + "=" * 60)
    print("SWEEP SUMMARY TABLE (sorted by Sharpe)")
    print("=" * 60)
    sweep_valid = sweep[sweep['n_trades'] > 0].sort_values('sharpe', ascending=False)
    print(sweep_valid[['config_name', 'n_trades', 'win_rate', 'avg_pnl', 
                       'sharpe', 'profit_factor']].to_string(index=False))
    
    best_trades = deep_dive_best(df, sweep)
    
    # Save
    sweep.to_csv(OUTPUT_DIR / "backtest_v2_sweep.csv", index=False)
    if len(best_trades) > 0:
        best_trades.to_csv(OUTPUT_DIR / "backtest_v2_best_trades.csv", index=False)
    
    print(f"\n✓ Results saved to {OUTPUT_DIR}")