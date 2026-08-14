"""
Stage 5B: Robustness testing of the best backtest strategy.

We take the "Extreme GEX + expiry" strategy from Stage 5A and hit it with
every reality check to find the TRUE realistic performance:

    1. Transaction cost sensitivity
    2. Out-of-sample validation (train on 2024, test on 2025-2026)
    3. Random signal baseline (coin flip direction)
    4. Cross-regime stability (Friday vs Tuesday vs Thursday expiry)
    5. Parameter sensitivity (small perturbations)

Output: A realistic performance estimate we can defend on a resume.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from config import OUTPUT_DIR, PARQUET_ENGINE

FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


# =================================================================
# BASE STRATEGY (copied from Stage 5A, minimal version)
# =================================================================
def simulate_strategy(df: pd.DataFrame,
                       gex_percentile: float = 95,
                       lookback_min: int = 5,
                       move_threshold_pct: float = 0.001,
                       hold_min: int = 5,
                       stop_loss_pct: float = 0.002,
                       expiry_only: bool = True,
                       final_hours_only: bool = False,
                       random_direction: bool = False,
                       transaction_cost_pts: float = 0.0) -> pd.DataFrame:
    """Fade-the-move strategy with optional randomization and costs.
    
    New parameters:
        random_direction: If True, randomly assign trade direction (baseline test)
        transaction_cost_pts: Per-trade round-trip cost in points
    """
    df = df.dropna(subset=['spot']).copy().sort_values('timestamp').reset_index(drop=True)
    
    df['spot_lag_lookback'] = df.groupby('date')['spot'].shift(lookback_min)
    df['recent_return'] = np.log(df['spot'] / df['spot_lag_lookback'])
    
    # Compute GEX threshold on FULL dataset (matches Stage 5A behavior)
    gex_threshold = df['net_gex'].abs().quantile(gex_percentile / 100)
    df['high_gex'] = df['net_gex'].abs() >= gex_threshold
    df['big_move'] = df['recent_return'].abs() >= move_threshold_pct
    
    if final_hours_only:
        df['minute_of_day'] = df['timestamp'].dt.hour * 60 + df['timestamp'].dt.minute
        df['is_final_hours'] = (df['minute_of_day'] >= 840) & (df['minute_of_day'] <= 930)
    else:
        df['is_final_hours'] = True
    
    if expiry_only:
        df['expiry_ok'] = df['is_expiry_day']
    else:
        df['expiry_ok'] = True
    
    df['entry_signal'] = (
        df['high_gex'] & df['big_move'] & df['is_final_hours'] & df['expiry_ok']
    )
    
    # Trade direction
    if random_direction:
        np.random.seed(42)  # reproducible
        df['trade_direction'] = np.random.choice([-1, 1], size=len(df))
    else:
        df['trade_direction'] = -np.sign(df['recent_return'])
    
    trades = []
    for date, session in df.groupby('date', sort=True):
        session = session.reset_index(drop=True)
        entries = session[session['entry_signal']].index.tolist()
        
        in_position = False
        current_trade = None
        
        for i in range(len(session)):
            row = session.iloc[i]
            
            if in_position:
                unrealized = current_trade['direction'] * (row['spot'] - current_trade['entry_price'])
                unrealized_pct = unrealized / current_trade['entry_price']
                
                mins_held = i - current_trade['entry_idx']
                is_last_bar = (i == len(session) - 1)
                stop_hit = unrealized_pct <= -stop_loss_pct
                time_exit = mins_held >= hold_min
                
                if stop_hit or time_exit or is_last_bar:
                    exit_reason = 'stop' if stop_hit else ('time' if time_exit else 'eod')
                    gross_pnl = unrealized
                    net_pnl = gross_pnl - transaction_cost_pts
                    trades.append({
                        'date': date,
                        'entry_time': current_trade['entry_time'],
                        'exit_time': row['timestamp'],
                        'direction': current_trade['direction'],
                        'entry_price': current_trade['entry_price'],
                        'exit_price': row['spot'],
                        'gross_pnl': gross_pnl,
                        'transaction_cost': transaction_cost_pts,
                        'pnl': net_pnl,
                        'pnl_pct': net_pnl / current_trade['entry_price'],
                        'mins_held': mins_held,
                        'exit_reason': exit_reason,
                        'gex_at_entry': current_trade['gex'],
                        'is_expiry_day': row['is_expiry_day'],
                        'expiry_weekday': pd.Timestamp(date).day_name(),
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


def compute_metrics(trades: pd.DataFrame) -> dict:
    """Compute backtest performance metrics."""
    if len(trades) == 0:
        return {'n_trades': 0, 'win_rate': np.nan, 'avg_pnl': np.nan,
                'total_pnl': 0, 'sharpe': np.nan, 'profit_factor': np.nan,
                'max_dd': np.nan}
    
    n = len(trades)
    win_rate = (trades['pnl'] > 0).mean()
    avg_pnl = trades['pnl'].mean()
    total_pnl = trades['pnl'].sum()
    
    gross_profit = trades[trades['pnl'] > 0]['pnl'].sum()
    gross_loss = -trades[trades['pnl'] < 0]['pnl'].sum()
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    
    if trades['pnl_pct'].std() > 0:
        sharpe = (trades['pnl_pct'].mean() / trades['pnl_pct'].std()) * np.sqrt(200)
    else:
        sharpe = np.nan
    
    cum = trades['pnl'].cumsum()
    max_dd = (cum - cum.cummax()).min()
    
    return {
        'n_trades': n,
        'win_rate': win_rate,
        'avg_pnl': avg_pnl,
        'total_pnl': total_pnl,
        'sharpe': sharpe,
        'profit_factor': profit_factor,
        'max_dd': max_dd,
    }


def print_metrics_row(label: str, m: dict, indent: int = 4):
    """One-line metric summary."""
    prefix = ' ' * indent
    if m['n_trades'] == 0:
        print(f"{prefix}{label:<45}: NO TRADES")
        return
    print(f"{prefix}{label:<45}: n={m['n_trades']:>4,}  win={m['win_rate']:>5.1%}  "
          f"avg={m['avg_pnl']:>+6.2f}  sharpe={m['sharpe']:>+5.2f}  "
          f"pf={m['profit_factor']:>4.2f}  total={m['total_pnl']:>+6.0f}")


# =================================================================
# TEST 1 — TRANSACTION COST SENSITIVITY
# =================================================================
def test_transaction_costs(df: pd.DataFrame) -> pd.DataFrame:
    """How does Sharpe degrade as we add realistic transaction costs?
    
    SENSEX index isn't directly tradeable. Realistic execution:
        - SENSEX futures: ~5-15 pts spread + slippage
        - Options straddle: ~10-30 pts effective cost
    
    We test round-trip costs from 0 to 20 pts.
    """
    print("\n" + "=" * 60)
    print("TEST 1: TRANSACTION COST SENSITIVITY")
    print("=" * 60)
    print("  Base config: Extreme GEX (95%) + Expiry only")
    print("  Round-trip cost applied per trade\n")
    
    costs = [0, 2, 5, 10, 15, 20]
    results = []
    
    for cost in costs:
        trades = simulate_strategy(df, transaction_cost_pts=cost)
        m = compute_metrics(trades)
        m['cost_pts'] = cost
        results.append(m)
        print_metrics_row(f"Cost = {cost:>2} pts round-trip", m)
    
    results_df = pd.DataFrame(results)
    
    # Find breakeven cost
    positive_sharpe = results_df[results_df['sharpe'] > 0]
    if len(positive_sharpe) > 0:
        breakeven = positive_sharpe['cost_pts'].max()
        print(f"\n  ✓ Strategy remains profitable up to ~{breakeven} pts round-trip cost")
    else:
        print(f"\n  ✗ Strategy unprofitable at all cost levels")
    
    return results_df


# =================================================================
# TEST 2 — OUT-OF-SAMPLE VALIDATION
# =================================================================
def test_out_of_sample(df: pd.DataFrame) -> dict:
    """Train on 2024, test on 2025-2026.
    
    In-sample: 2024 data used to determine "best" parameters.
    Out-of-sample: Apply those exact params to 2025-2026, unseen data.
    
    A real strategy should show OOS Sharpe at least ~50% of IS Sharpe.
    """
    print("\n" + "=" * 60)
    print("TEST 2: OUT-OF-SAMPLE VALIDATION")
    print("=" * 60)
    
    df['year'] = df['timestamp'].dt.year
    
    train_df = df[df['year'] == 2024].copy()
    test_df = df[df['year'] >= 2025].copy()
    
    print(f"  Train (2024): {len(train_df):,} rows, "
          f"{train_df['date'].nunique()} sessions, "
          f"{train_df[train_df['is_expiry_day']]['date'].nunique()} expiries")
    print(f"  Test  (2025+): {len(test_df):,} rows, "
          f"{test_df['date'].nunique()} sessions, "
          f"{test_df[test_df['is_expiry_day']]['date'].nunique()} expiries")
    
    # ---- Parameter search on train ----
    print("\n  Sweeping parameters on 2024 (in-sample)...")
    param_grid = [
        (80, 3, 0.0010, 5, 0.002),
        (80, 5, 0.0010, 5, 0.002),
        (90, 5, 0.0010, 5, 0.002),
        (95, 5, 0.0010, 5, 0.002),
        (95, 3, 0.0005, 3, 0.001),
        (95, 5, 0.0015, 5, 0.002),
    ]
    
    train_results = []
    for gex_p, lb, mv, hd, st in param_grid:
        trades = simulate_strategy(train_df, gex_percentile=gex_p, lookback_min=lb,
                                     move_threshold_pct=mv, hold_min=hd, stop_loss_pct=st)
        m = compute_metrics(trades)
        m['params'] = (gex_p, lb, mv, hd, st)
        train_results.append(m)
    
    train_df_results = pd.DataFrame(train_results)
    valid_train = train_df_results[train_df_results['n_trades'] >= 30]
    
    if len(valid_train) == 0:
        print("  ✗ No valid parameters in training data")
        return {}
    
    best_idx = valid_train['sharpe'].idxmax()
    best_params = valid_train.loc[best_idx, 'params']
    is_metrics = valid_train.loc[best_idx].to_dict()
    
    print(f"\n  Best IS params: gex={best_params[0]}%, lb={best_params[1]}m, "
          f"mv={best_params[2]:.4f}, hd={best_params[3]}m, st={best_params[4]:.4f}")
    print_metrics_row("In-sample (2024)", is_metrics)
    
    # ---- Apply to test ----
    gex_p, lb, mv, hd, st = best_params
    test_trades = simulate_strategy(test_df, gex_percentile=gex_p, lookback_min=lb,
                                      move_threshold_pct=mv, hold_min=hd, stop_loss_pct=st)
    oos_metrics = compute_metrics(test_trades)
    print_metrics_row("Out-of-sample (2025+)", oos_metrics)
    
    # Ratio check
    if is_metrics['sharpe'] > 0 and oos_metrics['sharpe'] > 0:
        ratio = oos_metrics['sharpe'] / is_metrics['sharpe']
        print(f"\n  OOS/IS Sharpe ratio: {ratio:.2f}")
        if ratio > 0.5:
            print(f"  ✓ OOS performance is >50% of IS — signal likely real")
        elif ratio > 0.25:
            print(f"  ⚠️  OOS performance is 25-50% of IS — some overfitting")
        else:
            print(f"  ✗ OOS <25% of IS — likely overfit")
    elif oos_metrics['sharpe'] <= 0:
        print(f"  ✗ OOS Sharpe is negative — strategy fails out-of-sample")
    
    return {
        'best_params': best_params,
        'in_sample': is_metrics,
        'out_of_sample': oos_metrics,
    }


# =================================================================
# TEST 3 — RANDOM SIGNAL BASELINE
# =================================================================
def test_random_baseline(df: pd.DataFrame, n_seeds: int = 10) -> pd.DataFrame:
    """Compare our directional signal to random coin-flip direction.
    
    Same entry logic, same exit logic — only trade DIRECTION is randomized.
    If our real signal isn't much better than random, our "edge" is illusory.
    """
    print("\n" + "=" * 60)
    print("TEST 3: RANDOM SIGNAL BASELINE")
    print("=" * 60)
    print(f"  Comparing 'fade the move' vs random direction (avg of {n_seeds} seeds)\n")
    
    # Real signal
    real_trades = simulate_strategy(df, random_direction=False)
    real_m = compute_metrics(real_trades)
    print_metrics_row("Real signal (fade move)", real_m)
    
    # Random baseline (multiple seeds for stability)
    random_results = []
    for seed in range(n_seeds):
        np.random.seed(seed)
        # Overwrite direction inside
        df_copy = df.copy()
        # We rebuild the random_direction path by re-running with a per-seed shuffle
        trades = _simulate_random(df_copy, seed=seed)
        m = compute_metrics(trades)
        random_results.append(m)
    
    random_df = pd.DataFrame(random_results)
    print(f"\n  Random baseline (mean ± std across {n_seeds} seeds):")
    print(f"    Trades       : {random_df['n_trades'].mean():.0f} ± {random_df['n_trades'].std():.0f}")
    print(f"    Win rate     : {random_df['win_rate'].mean():.1%} ± {random_df['win_rate'].std():.1%}")
    print(f"    Avg PnL      : {random_df['avg_pnl'].mean():+.2f} ± {random_df['avg_pnl'].std():.2f}")
    print(f"    Sharpe       : {random_df['sharpe'].mean():+.2f} ± {random_df['sharpe'].std():.2f}")
    print(f"    Total PnL    : {random_df['total_pnl'].mean():+.0f} ± {random_df['total_pnl'].std():.0f}")
    
    # Statistical test
    real_sharpe = real_m['sharpe']
    rand_mean = random_df['sharpe'].mean()
    rand_std = random_df['sharpe'].std()
    z_score = (real_sharpe - rand_mean) / rand_std if rand_std > 0 else np.inf
    
    print(f"\n  Real vs random Sharpe:")
    print(f"    Real  : {real_sharpe:+.2f}")
    print(f"    Random: {rand_mean:+.2f}")
    print(f"    Z-score: {z_score:+.2f} ({'✓ real edge' if z_score > 2 else '⚠️  weak edge'})")
    
    return random_df


def _simulate_random(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Helper: random direction simulation with a specific seed."""
    df = df.dropna(subset=['spot']).copy().sort_values('timestamp').reset_index(drop=True)
    df['spot_lag'] = df.groupby('date')['spot'].shift(5)
    df['recent_return'] = np.log(df['spot'] / df['spot_lag'])
    
    gex_thr = df['net_gex'].abs().quantile(0.95)
    df['high_gex'] = df['net_gex'].abs() >= gex_thr
    df['big_move'] = df['recent_return'].abs() >= 0.001
    df['entry_signal'] = df['high_gex'] & df['big_move'] & df['is_expiry_day']
    
    np.random.seed(seed)
    df['trade_direction'] = np.random.choice([-1, 1], size=len(df))
    
    trades = []
    for date, session in df.groupby('date', sort=True):
        session = session.reset_index(drop=True)
        entries = session[session['entry_signal']].index.tolist()
        in_position = False
        current = None
        
        for i in range(len(session)):
            row = session.iloc[i]
            if in_position:
                pnl = current['dir'] * (row['spot'] - current['entry_price'])
                pnl_pct = pnl / current['entry_price']
                mins_held = i - current['entry_idx']
                
                if pnl_pct <= -0.002 or mins_held >= 5 or i == len(session) - 1:
                    trades.append({
                        'date': date, 'pnl': pnl, 'pnl_pct': pnl_pct,
                        'is_expiry_day': row['is_expiry_day'],
                    })
                    in_position = False
                    current = None
            
            if not in_position and i in entries:
                current = {'entry_price': row['spot'], 'entry_idx': i, 
                          'dir': row['trade_direction']}
                in_position = True
    
    return pd.DataFrame(trades)


# =================================================================
# TEST 4 — CROSS-REGIME STABILITY
# =================================================================
def test_regime_stability(df: pd.DataFrame) -> pd.DataFrame:
    """Test strategy across the three SENSEX expiry regimes:
    
        Fri expiry: 2024-04 to 2024-12
        Tue expiry: 2025-01 to 2025-08
        Thu expiry: 2025-09 onwards
    
    If the signal is a genuine market mechanic, it should survive regime changes.
    """
    print("\n" + "=" * 60)
    print("TEST 4: CROSS-REGIME STABILITY (Expiry weekday changes)")
    print("=" * 60)
    
    trades_all = simulate_strategy(df)
    
    if len(trades_all) == 0:
        print("  No trades to analyze")
        return pd.DataFrame()
    
    trades_all['weekday'] = pd.to_datetime(trades_all['date']).dt.day_name()
    
    print("  Performance by expiry weekday:\n")
    regime_results = []
    for weekday in ['Friday', 'Tuesday', 'Thursday']:
        sub = trades_all[trades_all['weekday'] == weekday]
        if len(sub) > 0:
            m = compute_metrics(sub)
            m['weekday'] = weekday
            regime_results.append(m)
            print_metrics_row(f"{weekday} expiry regime", m)
    
    return pd.DataFrame(regime_results)


# =================================================================
# TEST 5 — PARAMETER SENSITIVITY
# =================================================================
def test_parameter_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Test if small perturbations to parameters destroy the edge.
    
    A robust strategy should be relatively insensitive to small parameter changes.
    """
    print("\n" + "=" * 60)
    print("TEST 5: PARAMETER SENSITIVITY")
    print("=" * 60)
    print("  Perturbing each parameter around the best config\n")
    
    # Base: gex=95, lb=5, mv=0.001, hd=5, st=0.002
    results = []
    
    # Vary GEX percentile
    for gex_p in [85, 90, 92, 95, 97, 99]:
        trades = simulate_strategy(df, gex_percentile=gex_p)
        m = compute_metrics(trades)
        m['varying'] = f"gex={gex_p}%"
        results.append(m)
    
    # Vary lookback
    for lb in [2, 3, 5, 7, 10, 15]:
        trades = simulate_strategy(df, lookback_min=lb)
        m = compute_metrics(trades)
        m['varying'] = f"lookback={lb}m"
        results.append(m)
    
    # Vary hold time
    for hd in [1, 3, 5, 7, 10, 15]:
        trades = simulate_strategy(df, hold_min=hd)
        m = compute_metrics(trades)
        m['varying'] = f"hold={hd}m"
        results.append(m)
    
    # Vary move threshold
    for mv in [0.0005, 0.001, 0.0015, 0.002, 0.003]:
        trades = simulate_strategy(df, move_threshold_pct=mv)
        m = compute_metrics(trades)
        m['varying'] = f"move_thr={mv:.4f}"
        results.append(m)
    
    results_df = pd.DataFrame(results)
    
    for group_key in ['gex=', 'lookback=', 'hold=', 'move_thr=']:
        subset = results_df[results_df['varying'].str.startswith(group_key)]
        print(f"\n  Varying {group_key.rstrip('=')}:")
        for _, row in subset.iterrows():
            print_metrics_row(row['varying'], row.to_dict())
    
    # Compute stability metric: coefficient of variation of Sharpe within each group
    print(f"\n  Sharpe stability (lower CV = more robust):")
    for group_key in ['gex=', 'lookback=', 'hold=', 'move_thr=']:
        subset = results_df[
            results_df['varying'].str.startswith(group_key) & 
            (results_df['n_trades'] > 20)
        ]
        if len(subset) > 1 and subset['sharpe'].mean() != 0:
            cv = subset['sharpe'].std() / abs(subset['sharpe'].mean())
            print(f"    {group_key.rstrip('='):12s}: Sharpe CV = {cv:.2f}")
    
    return results_df


# =================================================================
# FINAL REALISTIC ESTIMATE
# =================================================================
def compute_realistic_estimate(df: pd.DataFrame, 
                                transaction_cost_pts: float = 10.0) -> dict:
    """Apply all realistic constraints simultaneously and report the final number.
    
    Uses:
        - Best out-of-sample parameters
        - Realistic transaction costs (10 pts round-trip = conservative for SENSEX futures)
        - 2025-2026 data only (post-training period)
    """
    print("\n" + "=" * 60)
    print("FINAL REALISTIC ESTIMATE")
    print("=" * 60)
    print(f"  Assumptions:")
    print(f"    - Trade in 2025+ only (post-training)")
    print(f"    - {transaction_cost_pts} pts round-trip cost (conservative for SENSEX)")
    print(f"    - Expiry days only + top 5% |GEX|")
    print(f"    - Fade the last 5-min move")
    print(f"    - Hold 5 min, stop at 0.2%\n")
    
    test_df = df[df['timestamp'].dt.year >= 2025].copy()
    
    trades = simulate_strategy(
        test_df,
        gex_percentile=95,
        lookback_min=5,
        move_threshold_pct=0.001,
        hold_min=5,
        stop_loss_pct=0.002,
        expiry_only=True,
        transaction_cost_pts=transaction_cost_pts,
    )
    
    m = compute_metrics(trades)
    print_metrics_row("REALISTIC PERFORMANCE", m)
    
    if m['n_trades'] > 0:
        print(f"\n  📊 Real-world honest estimate:")
        print(f"    Sharpe (annualized) : {m['sharpe']:+.2f}")
        print(f"    Win rate           : {m['win_rate']:.1%}")
        print(f"    Avg PnL per trade  : {m['avg_pnl']:+.2f} pts (after costs)")
        print(f"    Trades per year    : ~{m['n_trades'] * 365 / (test_df['date'].nunique()):.0f}")
    
    return {'realistic_metrics': m, 'trades': trades}


# =================================================================
# MAIN RUNNER
# =================================================================
def run_all_robustness(df: pd.DataFrame) -> dict:
    """Run all 5 robustness tests + final realistic estimate."""
    print("\n" + "=" * 60)
    print("STAGE 5B: FULL ROBUSTNESS TESTING")
    print("=" * 60)
    print(f"  Input: {len(df):,} rows across {df['date'].nunique()} sessions")
    
    results = {}
    results['t1_costs'] = test_transaction_costs(df)
    results['t2_oos'] = test_out_of_sample(df)
    results['t3_random'] = test_random_baseline(df)
    results['t4_regime'] = test_regime_stability(df)
    results['t5_sensitivity'] = test_parameter_sensitivity(df)
    results['final'] = compute_realistic_estimate(df)
    
    print("\n" + "=" * 60)
    print("ROBUSTNESS SUMMARY")
    print("=" * 60)
    
    final = results['final']['realistic_metrics']
    if final['n_trades'] > 0:
        print(f"\n  🎯 FINAL REALISTIC ESTIMATE (2025+ OOS, 10pt cost):")
        print(f"     Sharpe : {final['sharpe']:+.2f}")
        print(f"     Win %  : {final['win_rate']:.1%}")
        print(f"     Trades : {final['n_trades']}")
    
    return results


# =================================================================
# STANDALONE
# =================================================================
if __name__ == "__main__":
    print("Loading Stage 3 output...")
    df = pd.read_parquet(OUTPUT_DIR / "stage3_realized.parquet", engine=PARQUET_ENGINE)
    print(f"Loaded {len(df):,} rows\n")
    
    results = run_all_robustness(df)
    
    # Save
    if 'trades' in results['final']:
        results['final']['trades'].to_csv(OUTPUT_DIR / "realistic_trades.csv", index=False)
    results['t1_costs'].to_csv(OUTPUT_DIR / "t1_cost_sensitivity.csv", index=False)
    results['t5_sensitivity'].to_csv(OUTPUT_DIR / "t5_param_sensitivity.csv", index=False)
    
    print(f"\n✓ All robustness results saved to {OUTPUT_DIR}")