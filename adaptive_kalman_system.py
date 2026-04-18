import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import os

class AdaptiveKalmanFilter:
    """
    Adaptive Kalman Filter for estimating Fair Value and Trend Slope.
    State: [price_level, slope]
    """
    def __init__(self, initial_price, proc_noise_level=1e-9, proc_noise_slope=1e-12, meas_noise=1e-4):
        # State: [fair_value, slope]
        self.x = np.array([initial_price, 0.0])
        
        # State Covariance matrix
        self.P = np.eye(2) * 1.0
        
        # State Transition matrix (m_t = m_t-1 + s_t-1; s_t = s_t-1)
        self.F = np.array([[1.0, 1.0],
                           [0.0, 1.0]])
        
        # Observation matrix (y_t = m_t)
        self.H = np.array([[1.0, 0.0]])
        
        # Process Noise Covariance
        self.Q = np.array([[proc_noise_level, 0.0],
                           [0.0, proc_noise_slope]])
        
        # Measurement Noise Covariance
        self.R = np.array([[meas_noise]])
        
        # For Adaptation
        self.innovation_window = []
        self.window_size = 20

    def predict(self):
        # x = F * x
        self.x = np.dot(self.F, self.x)
        # P = F * P * F^T + Q
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x, self.P

    def update(self, measurement):
        # Innovation: z = y - H * x
        z = measurement - np.dot(self.H, self.x)
        
        # Innovation Covariance: S = H * P * H^T + R
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        
        # Kalman Gain: K = P * H^T * S^-1
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        # Update State: x = x + K * z
        self.x = self.x + np.dot(K, z)
        
        # Update Covariance: P = (I - K * H) * P
        I = np.eye(2)
        self.P = np.dot(I - np.dot(K, self.H), self.P)
        
        # Adaptation of R based on innovations
        self.innovation_window.append(z[0])
        if len(self.innovation_window) > self.window_size:
            self.innovation_window.pop(0)
            # Empirical variance of innovations
            innovation_var = np.var(self.innovation_window)
            # Update R (slowly)
            self.R[0,0] = 0.95 * self.R[0,0] + 0.05 * max(innovation_var, 1e-6)
            
        return self.x, self.P, z[0]

class AdaptiveTradingSystem:
    def __init__(self, initial_capital=10000, risk_per_trade=0.01):
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.position = 0 
        self.entry_price = 0
        self.entry_time = None
        self.stop_loss = 0
        self.qty = 0
        self.trades = []
        
        # Institutional Sniper Parameters
        self.macro_slope_min = 0.00015 
        self.z_entry = 5.0             
        self.z_exit = 1.5              # Enough meat to cover 0.05% slippage
        self.sl_pct = 0.020            
        self.maker_fee = 0.0002          
        self.slippage = 0.0005         
        
    def _calculate_ker(self, series, period=20):
        direction = abs(series.diff(period))
        volatility = series.diff().abs().rolling(period).sum()
        return (direction / volatility).fillna(0)

    def run_backtest(self, df_15m, df_4h):
        print(f"Starting INSTITUTIONAL SNIPER Backtest...")
        kf_15m = AdaptiveKalmanFilter(initial_price=np.log(df_15m['close'].iloc[0]))
        kf_4h = AdaptiveKalmanFilter(initial_price=np.log(df_4h['close'].iloc[0]))
        df_15m['ker'] = self._calculate_ker(df_15m['close'])
        aligned_4h = df_4h.reindex(df_15m.index, method='ffill')
        
        regime_stats = {"BULL": {"pnl": 0, "trades": 0}, 
                        "BEAR": {"pnl": 0, "trades": 0}, 
                        "NEUTRAL": {"pnl": 0, "trades": 0}}
        
        for i in tqdm(range(len(df_15m))):
            price = df_15m['close'].iloc[i]
            time = df_15m.index[i]
            ker = df_15m['ker'].iloc[i]
            
            kf_15m.predict(); kf_15m.update(np.log(price))
            kf_4h.predict(); kf_4h.update(np.log(aligned_4h['close'].iloc[i]))
            
            uncertainty_15m = np.sqrt(kf_15m.P[0, 0])
            z_score = (np.log(price) - kf_15m.x[0]) / (uncertainty_15m + 1e-9)
            macro_slope = kf_4h.x[1]
            
            slope_score = min(1.0, abs(macro_slope) / (self.macro_slope_min * 2))
            current_regime = "BULL" if macro_slope > self.macro_slope_min else \
                             "BEAR" if macro_slope < -self.macro_slope_min else "NEUTRAL"

            if self.position != 0:
                exit_signal = ""
                if self.position == 1:
                    if z_score >= self.z_exit: exit_signal = "SNIPER_TP_LONG"
                    elif price <= self.stop_loss: exit_signal = "SL_LONG"
                else:
                    if z_score <= -self.z_exit: exit_signal = "SNIPER_TP_SHORT"
                    elif price >= self.stop_loss: exit_signal = "SL_SHORT"
                
                if exit_signal: 
                    pnl = self._close_position(price, time, exit_signal)
                    regime_stats[current_regime]["pnl"] += pnl
                    regime_stats[current_regime]["trades"] += 1

            # ENTRY: Fuzzy Regime Scaling (Risk * KER * Slope_Score)
            if self.position == 0 and current_regime != "NEUTRAL":
                fuzzy_risk_mult = ker * slope_score
                if fuzzy_risk_mult > 0.2:
                    if current_regime == "BULL" and z_score < -self.z_entry:
                        self._open_position(price, time, 1, uncertainty_15m, f"SNIPER_LONG_{fuzzy_risk_mult:.2f}", fuzzy_risk_mult)
                    elif current_regime == "BEAR" and z_score > self.z_entry:
                        self._open_position(price, time, -1, uncertainty_15m, f"SNIPER_SHORT_{fuzzy_risk_mult:.2f}", fuzzy_risk_mult)
        
        self._print_stats(regime_stats)
        return df_15m

    def _open_position(self, price, time, side, uncertainty, label, multiplier=1.0):
        self.position, self.entry_price, self.entry_time = side, price, time
        base_qty = (self.capital * self.risk_per_trade) / (price * self.sl_pct)
        self.qty = base_qty * multiplier
        self.stop_loss = price * (1 - self.sl_pct) if side == 1 else price * (1 + self.sl_pct)
        self.capital -= (price * self.qty * (self.maker_fee + self.slippage))
        self.trades.append({"time": time, "type": label, "price": price, "qty": self.qty})

    def _close_position(self, price, time, label):
        pnl = (price - self.entry_price) * self.qty if self.position == 1 else (self.entry_price - price) * self.qty
        fees = (price * self.qty * (self.maker_fee + self.slippage))
        net_pnl = pnl - fees
        self.capital += (pnl - fees)
        self.trades.append({"time": time, "type": label, "price": price, "pnl": net_pnl, "capital": self.capital})
        self.position, self.qty, self.entry_time, self.stop_loss = 0, 0, None, 0
        return net_pnl

    def _print_stats(self, regime_stats):
        if not self.trades: return
        tdf = pd.DataFrame([t for t in self.trades if 'pnl' in t])
        if tdf.empty: return
        
        # Advanced Metrics
        daily_returns = tdf.set_index('time')['pnl'].resample('D').sum() / self.initial_capital
        sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365)) if daily_returns.std() != 0 else 0
        neg_returns = daily_returns[daily_returns < 0]
        sortino = (daily_returns.mean() / neg_returns.std() * np.sqrt(365)) if neg_returns.std() != 0 else 0
        
        # Drawdown
        equity_curve = tdf['capital']
        running_max = equity_curve.cummax()
        drawdown = (equity_curve - running_max) / running_max
        max_dd = drawdown.min() * 100
        
        profit_factor = tdf[tdf['pnl'] > 0]['pnl'].sum() / abs(tdf[tdf['pnl'] < 0]['pnl'].sum())
        
        print("\n" + "="*40)
        print(f"{'SECTION 11 ANALYTICS REPORT':^40}")
        print("="*40)
        print(f"Final Capital:   ${self.capital:,.2f}")
        print(f"Total ROI:       {(self.capital/self.initial_capital-1)*100:.2f}%")
        print(f"Win Rate:        {(tdf['pnl'] > 0).mean()*100:.2f}%")
        print(f"Total Trades:    {len(tdf)}")
        print(f"Profit Factor:   {profit_factor:.2f}")
        print(f"Sharpe Ratio:    {sharpe:.2f}")
        print(f"Sortino Ratio:   {sortino:.2f}")
        print(f"Max Drawdown:    {max_dd:.2f}%")
        print("-" * 40)
        print(f"{'REGIME PERFORMANCE':^40}")
        for r, s in regime_stats.items():
            avg_pnl = s['pnl'] / s['trades'] if s['trades'] > 0 else 0
            print(f"{r:<8} | Trades: {s['trades']:<4} | Net PnL: ${s['pnl']:>8.2f} | Avg: ${avg_pnl:>6.2f}")
        print("="*40 + "\n")

    def plot_results(self, df):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        ax1.plot(df.index, df['close'], color='black', alpha=0.3)
        for t in self.trades:
            if 'LONG' in t['type']: ax1.scatter(t['time'], t['price'], marker='^', color='green')
            elif 'SHORT' in t['type']: ax1.scatter(t['time'], t['price'], marker='v', color='red')
        ax1.set_title("Aligned MTF Kalman Strategy")
        
        equity = [self.initial_capital]
        times = [df.index[0]]
        for t in self.trades:
            if 'pnl' in t:
                equity.append(t['capital'])
                times.append(t['time'])
        ax2.step(times, equity, where='post', color='green')
        ax2.set_title("Equity Curve")
        plt.tight_layout()
        plt.savefig("adaptive_kalman_results.png")

if __name__ == "__main__":
    data_path = Path("data/BTCUSDT_futures_1m.csv")
    if not data_path.exists(): exit()
    df = pd.read_csv(data_path)
    df['open_time'] = pd.to_datetime(df['open_time'])
    df.set_index('open_time', inplace=True)
    
    print("Preparing MTF Data...")
    df_15m = df.resample('15min').agg({'open':'first','high':'max','low':'min','close':'last', 'volume':'sum'}).dropna()
    df_4h = df.resample('4H').agg({'open':'first','high':'max','low':'min','close':'last', 'volume':'sum'}).dropna()
    
    # Backtest on FULL DATA history
    system = AdaptiveTradingSystem()
    results_df = system.run_backtest(df_15m, df_4h)
    
    print("\n--- AUDIT LOG: FIRST 5 TRADES ---")
    for t in system.trades[:10]: # 10 entries = 5 full trades
        if 'pnl' in t:
             print(f"TIME: {t['time']} | TYPE: {t['type']} | PRICE: {t['price']:.2f} | PnL: ${t['pnl']:.2f} | CAP: ${t['capital']:.2f}")

    print("\nGenerating performance plots...")
    system.plot_results(results_df)
    print("Done. Image saved as 'adaptive_kalman_results.png'")
