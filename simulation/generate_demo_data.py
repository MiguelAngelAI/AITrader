# simulation/generate_demo_data.py
import numpy as np, pandas as pd
from datetime import datetime, timedelta
np.random.seed(42)

N = 200
base_time = datetime.now() - timedelta(hours=6)
prices = np.cumsum(np.random.randn(N) * 0.002) + 0.12  # precio relativo tipo DOGE/USDT
side = np.random.choice(['LONG','SHORT'], size=N)
prob = np.clip(np.random.normal(0.62, 0.12, N), 0, 1)
atr = np.abs(np.random.normal(0.006, 0.002, N))
volrel = np.clip(np.random.normal(1.0, 0.3, N), 0.2, None)
blocked_reason = np.random.choice(
    ['ATR_LOW','VOL_LOW','COOLDOWN','RISK_LIMIT','NONE'], size=N, p=[0.18,0.18,0.14,0.1,0.4]
)

# --- Log de operaciones (algunas bloqueadas, otras ejecutadas)
rows=[]
equity=0.0
for i in range(N):
    t = base_time + timedelta(minutes=i)
    executed = blocked_reason[i] == 'NONE' and prob[i] >= 0.55
    entry = prices[i]
    # TP/SL por ATR
    tp = entry + (atr[i]*2 if side[i]=='LONG' else -atr[i]*2)
    sl = entry - (atr[i]*1.2 if side[i]=='LONG' else -atr[i]*1.2)
    # resultado simulado
    pnl = 0.0
    hit = 'BLOCKED'
    if executed:
        move = np.random.normal(0.0007 if prob[i]>0.65 else -0.0003, atr[i])
        exitp = entry + move if side[i]=='LONG' else entry - move
        pnl = (exitp - entry) if side[i]=='LONG' else (entry - exitp)
        hit = 'WIN' if pnl>0 else 'LOSS'
        equity += pnl
    rows.append({
        'timestamp': t.isoformat(timespec='seconds'),
        'symbol': 'DOGEUSDT',
        'side': side[i],
        'prob': round(prob[i],4),
        'price_entry': round(entry,6),
        'tp': round(tp,6),
        'sl': round(sl,6),
        'atr': round(atr[i],6),
        'volrel': round(volrel[i],3),
        'executed': int(executed),
        'blocked_reason': blocked_reason[i] if not executed else 'NONE',
        'result': hit,
        'pnl': round(pnl,6),
        'equity_curve': round(equity,6)
    })
df_ops = pd.DataFrame(rows)
df_ops.to_csv('log_operaciones.csv', index=False)

# --- Near-miss simuladas (cuando no ejecutó, ¿qué habría pasado?)
nm=[]
for i in range(N):
    if df_ops.loc[i,'executed']==0:
        t = base_time + timedelta(minutes=i)
        entry = prices[i]
        hypothetical = entry + np.random.normal(0, atr[i])
        pnl15m = np.random.normal(0, atr[i]/2)
        nm.append({
            'timestamp': t.isoformat(timespec='seconds'),
            'symbol':'DOGEUSDT',
            'side': side[i],
            'entry_price': round(entry,6),
            'hypo_exit_15m': round(entry + (pnl15m if side[i]=='LONG' else -pnl15m),6),
            'blocked_reason': df_ops.loc[i,'blocked_reason'],
            'delta_15m': round(pnl15m if side[i]=='LONG' else -pnl15m,6)
        })
pd.DataFrame(nm).to_csv('simulated_trades.csv', index=False)

# --- Diagnósticos mínimos
df_dyn = df_ops[['timestamp','blocked_reason','prob','atr','volrel','executed']].copy()
df_dyn.rename(columns={'blocked_reason':'reason'}, inplace=True)
df_dyn.to_csv('diagnostico_dinamicos.csv', index=False)

df_nt = df_ops[df_ops['executed']==0][['timestamp','blocked_reason','prob']].copy()
df_nt.rename(columns={'blocked_reason':'reason'}, inplace=True)
df_nt.to_csv('diagnostico_notrades.csv', index=False)

print('✅ Datos demo generados en raíz del repo:')
print('   - log_operaciones.csv')
print('   - simulated_trades.csv')
print('   - diagnostico_dinamicos.csv')
print('   - diagnostico_notrades.csv')
