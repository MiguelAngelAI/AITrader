# dashboard/app.py
import os, pandas as pd, numpy as np, streamlit as st

# Configuración básica de la página
st.set_page_config(page_title="AITrader Dashboard", layout="wide")

# Función reutilizable para cargar CSVs
@st.cache_data
def load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

# Cargar archivos desde la carpeta simulation/
ops  = load_csv(os.path.join('..', 'simulation', 'log_operaciones.csv'))
near = load_csv(os.path.join('..', 'simulation', 'simulated_trades.csv'))
dyn  = load_csv(os.path.join('..', 'simulation', 'diagnostico_dinamicos.csv'))

st.title("AITrader — Monitoreo & Insights")

# Verificar si se cargaron correctamente los datos
if ops.empty:
    st.info("No se encontraron CSVs. Generá datos demo en `simulation/generate_demo_data.py` y recargá.")
    st.stop()

# Preparar datos
ops['timestamp'] = pd.to_datetime(ops['timestamp'])
ops = ops.sort_values('timestamp')

# Crear pestañas del dashboard
tab1, tab2, tab3 = st.tabs(["📌 Señales", "🧪 Diagnóstico", "📈 PnL"])

# PESTAÑA 1: Señales recientes
with tab1:
    st.subheader("Últimas señales y filtros")
    col1, col2, col3 = st.columns(3)

    total_executed = int(ops['executed'].sum())
    winrate = (
        ops.query('executed == 1 and result == "WIN"').shape[0]
        / max(1, ops.query('executed == 1').shape[0])
    ) * 100
    total_blocked = int((ops['executed'] == 0).sum())

    col1.metric("Trades ejecutados", total_executed)
    col2.metric("Winrate (ejecutados)", f"{winrate:.1f}%")
    col3.metric("Bloqueos", total_blocked)

    st.dataframe(
        ops.tail(30)[
            ['timestamp', 'symbol', 'side', 'prob', 'price_entry', 'executed', 'blocked_reason', 'result', 'pnl']
        ]
    )

# PESTAÑA 2: Diagnóstico de bloqueos y near-miss
with tab2:
    st.subheader("Bloqueos y near-miss")

    if not dyn.empty:
        blocks = dyn.groupby('reason', dropna=False)['reason'].count().sort_values(ascending=False)
        blocks_df = blocks.rename('count').reset_index()
        st.caption("Cantidad de bloqueos por motivo")
        st.bar_chart(blocks_df)

    if not near.empty:
        st.caption("Delta promedio a 15m por motivo (near-miss)")
        g = near.groupby('blocked_reason')['delta_15m'].mean().sort_values(ascending=False)
        g_df = g.rename('avg_delta_15m').reset_index()
        st.bar_chart(g_df)

# PESTAÑA 3: PnL y curva de equity
with tab3:
    st.subheader("Equity curve & PnL")

    # Curva acumulada
    eq = ops[['timestamp', 'equity_curve']].set_index('timestamp')
    st.line_chart(eq)

    # PnL por trade
    st.caption("PnL por trade (últimos 100)")
    st.bar_chart(ops.tail(100).set_index('timestamp')['pnl'])
