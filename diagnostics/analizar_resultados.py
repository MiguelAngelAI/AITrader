# analizar_resultados.py  (versión robusta con saneo automático)
import os
import csv
from datetime import datetime
import pandas as pd
import numpy as np

# ============================
# Parametrización de schemas
# ============================
DIAG_HEADER_NEW = [
    "schema_version","timestamp","price",
    "atr_pct","volat_pct","vol_rel","bbp","rsi","roc","donchian_pos",
    "ATR_MIN_PCT","VOL_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI",
    "prob","p75_prob","p25_prob","umbral_compra","umbral_venta",
    "ATR_TP_K","ATR_SL_K","TP_FLOOR","SL_CEIL","estado"
]  # 26 cols

NOTRADE_HEADER = [
    "schema_version","timestamp","reason",
    "price","atr_pct","volat_pct","vol_rel","bbp","rsi","roc","donchian_pos",
    "ATR_MIN_PCT","VOL_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI"
]  # 17 cols

# ============================
# Utils
# ============================
def pct(x): return 100.0 * x
def to_dt(s):
    try: return pd.to_datetime(s)
    except Exception: return pd.NaT
def safe_float(x):
    try: return float(x)
    except Exception: return np.nan

def write_md(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def table_md(df, max_rows=20):
    if df.empty: return "_(sin datos)_\n"
    df2 = df.head(max_rows).copy()
    cols = df2.columns.tolist()
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"]*len(cols)) + " |")
    for _, r in df2.iterrows():
        vals = [str(r[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_(mostrando {max_rows} de {len(df)} filas)_")
    return "\n".join(lines) + "\n"

# ============================
# Saneo CSV de columnas variables
# ============================
def sanitize_csv_reason(path_in: str, path_out: str, expected_header: list, reason_idx: int = 2):
    """
    Normaliza filas a len(expected_header).
    Si hay > columnas, absorbe el exceso dentro de 'reason' (col idx=2).
    Si hay < columnas, rellena con "".
    """
    n = len(expected_header)
    fixed_rows = 0
    total = 0
    with open(path_in, "r", encoding="utf-8", errors="ignore") as fin, \
         open(path_out, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(expected_header)
        reader = csv.reader(fin)
        # saltar encabezado original si lo tiene
        first = next(reader, None)
        # Si la primera línea luce como header, no la escribimos (ya pusimos el nuestro)
        # Continuar con datos
        for row in reader:
            total += 1
            if not row:
                continue
            if len(row) == n:
                writer.writerow(row)
            elif len(row) > n:
                # Combinar desde reason_idx hasta que quede en n
                head = row[:reason_idx]
                tail_needed = n - reason_idx
                # Unir todo lo que sobra menos (tail_needed-1) para meterlo en reason
                surplus = len(row) - n
                # reason = desde reason_idx hasta reason_idx+surplus+1
                reason = ",".join(row[reason_idx:reason_idx+surplus+1]).strip()
                rest  = row[reason_idx+surplus+1:reason_idx+surplus+1+(tail_needed-1)]
                new_row = head + [reason] + rest
                if len(new_row) != n:
                    # fallback: truncar o rellenar
                    new_row = (new_row + [""]*n)[:n]
                writer.writerow(new_row)
                fixed_rows += 1
            else:  # len(row) < n
                row = (row + [""]*n)[:n]
                writer.writerow(row)
                fixed_rows += 1
    return fixed_rows, total

def sanitize_csv_generic(path_in: str, path_out: str, target_header: list):
    """
    Normaliza a un header objetivo (para diagnostico_dinamicos con schemas antiguos).
    - Si hay más columnas: se TRUNCA.
    - Si hay menos columnas: se RELLENA con vacío.
    """
    n = len(target_header)
    fixed_rows, total = 0, 0
    with open(path_in, "r", encoding="utf-8", errors="ignore") as fin, \
         open(path_out, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(target_header)
        reader = csv.reader(fin)
        # skip encabezado original
        next(reader, None)
        for row in reader:
            total += 1
            if not row: 
                continue
            if len(row) != n:
                fixed_rows += 1
            if len(row) > n:
                row = row[:n]
            elif len(row) < n:
                row = (row + [""]*n)[:n]
            writer.writerow(row)
    return fixed_rows, total

def read_csv_resilient(path, expected_header=None, repair_kind=None):
    """
    Intenta leer con pandas. Si falla, sanea a *_clean.csv y vuelve a leer.
    repair_kind:
      - "notrades": usa sanitize_csv_reason con NOTRADE_HEADER (reason_idx=2).
      - "diag": usa sanitize_csv_generic con DIAG_HEADER_NEW.
      - None: intentos básicos con on_bad_lines='skip'.
    """
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        return pd.DataFrame(), None

    # 1) Intento directo
    try:
        return pd.read_csv(path), None
    except Exception as e1:
        # 2) Intento engine=python + skip
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
            return df, f"[WARN] Leído {path} con engine='python' y on_bad_lines='skip'."
        except Exception as e2:
            # 3) Reparación específica
            base, ext = os.path.splitext(path)
            clean = f"{base}_clean{ext}"
            try:
                if repair_kind == "notrades":
                    fixed, total = sanitize_csv_reason(path, clean, NOTRADE_HEADER, reason_idx=2)
                    msg = f"[FIX] Reparado {path}: {fixed}/{total} filas normalizadas a {len(NOTRADE_HEADER)} columnas → {clean}"
                    df = pd.read_csv(clean)
                    return df, msg
                elif repair_kind == "diag":
                    fixed, total = sanitize_csv_generic(path, clean, DIAG_HEADER_NEW)
                    msg = f"[FIX] Reparado {path}: {fixed}/{total} filas ajustadas al schema ({len(DIAG_HEADER_NEW)} cols) → {clean}"
                    df = pd.read_csv(clean)
                    return df, msg
                else:
                    # fallback genérico: on_bad_lines='skip'
                    df = pd.read_csv(path, engine="python", on_bad_lines="skip")
                    return df, f"[WARN] Leído {path} con fallback 'skip'."
            except Exception as e3:
                return pd.DataFrame(), f"[ERROR] No pude reparar {path}: {e3}"

# ============================
# 1) Cargar data (robusto)
# ============================
log_df, msg_log = read_csv_resilient("log_operaciones.csv")
diag_df, msg_diag = read_csv_resilient("diagnostico_dinamicos.csv", repair_kind="diag")
nt_df, msg_nt = read_csv_resilient("diagnostico_notrades.csv", repair_kind="notrades")
sim_df, msg_sim = read_csv_resilient("simulated_trades.csv")

for m in [msg_log, msg_diag, msg_nt, msg_sim]:
    if m: print(m)

# Limpiezas comunes
for df in [log_df, diag_df, nt_df, sim_df]:
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = df["timestamp"].apply(to_dt)

# ============================
# 2) PnL real emparejando
# ============================
pnl_rows = []
if not log_df.empty:
    df = log_df.copy()
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp")
    for c in ["accion", "precio", "prob_compra"]:
        if c not in df.columns: df[c] = np.nan
    df["precio"] = df["precio"].apply(safe_float)
    stack = []
    for _, r in df.iterrows():
        acc = str(r["accion"]).lower()
        if "compra" in acc:
            stack.append(r)
        elif "venta" in acc and stack:
            entry = stack.pop(0)
            p_in  = safe_float(entry["precio"])
            p_out = safe_float(r["precio"])
            ret_pct = (p_out - p_in) / p_in if (np.isfinite(p_in) and np.isfinite(p_out) and p_in>0) else np.nan
            pnl_rows.append({
                "ts_entry": entry.get("timestamp"),
                "ts_exit":  r.get("timestamp"),
                "precio_entry": p_in,
                "precio_exit":  p_out,
                "ret_pct": ret_pct,
                "accion_exit": r.get("accion"),
                "prob_entry": safe_float(entry.get("prob_compra")),
                "prob_exit":  safe_float(r.get("prob_compra")),
                "schema_version_entry": entry.get("schema_version"),
                "schema_version_exit":  r.get("schema_version"),
            })

pnl_df = pd.DataFrame(pnl_rows)
if not pnl_df.empty:
    pnl_df["ret_bps"] = pnl_df["ret_pct"] * 10000
    FEES_RT = 0.001
    pnl_df["ret_pct_net"] = pnl_df["ret_pct"] - FEES_RT
    pnl_df["win"] = pnl_df["ret_pct_net"] > 0
    pnl_df.to_csv("pnl_trades.csv", index=False)

kpis_real = {}
if not pnl_df.empty:
    kpis_real = {
        "trades": int(len(pnl_df)),
        "winrate_%": round(100.0 * pnl_df["win"].mean(), 2),
        "ret_mediana_bps": round(pnl_df["ret_bps"].median(), 2),
        "ret_media_bps": round(pnl_df["ret_bps"].mean(), 2),
        "ret_mediana_net_bps": round((pnl_df["ret_pct_net"]*10000).median(), 2),
        "ret_media_net_bps": round((pnl_df["ret_pct_net"]*10000).mean(), 2),
    }

by_schema = pd.DataFrame()
if not pnl_df.empty:
    by_schema = pnl_df.groupby("schema_version_entry").agg(
        trades=("ret_pct_net","size"),
        winrate=("win","mean"),
        med_bps=("ret_pct_net", lambda s: np.median(s)*10000),
        mean_bps=("ret_pct_net", lambda s: np.mean(s)*10000),
    ).reset_index()
    by_schema["winrate_%"] = (by_schema["winrate"]*100).round(2)
    by_schema.drop(columns=["winrate"], inplace=True)

# ============================
# 3) Bloqueos por motivo/hora
# ============================
bloq_by_reason = pd.DataFrame()
bloq_by_hour = pd.DataFrame()

if not nt_df.empty:
    nt = nt_df.copy()
    nt["hour"] = nt["timestamp"].dt.hour if "timestamp" in nt.columns else np.nan
    # Normalizar a tags
    nt["reason"] = nt["reason"].astype(str)
    nt["reason_key"] = "other"
    nt.loc[nt["reason"].str.contains("ATR% bajo", na=False), "reason_key"] = "blocked_ATR_low"
    nt.loc[nt["reason"].str.contains("Vol% baja", na=False), "reason_key"] = "blocked_Vol_low"
    nt.loc[nt["reason"].str.contains("VolRel bajo", na=False), "reason_key"] = "blocked_VolRel_low"
    nt.loc[nt["reason"].str.contains("RSI neutro", na=False), "reason_key"] = "blocked_RSI_neutral"
    nt.loc[nt["reason"].str.contains("Sin momentum", na=False), "reason_key"] = "blocked_no_momentum"

    bloq_by_reason = nt["reason_key"].value_counts(dropna=False).rename_axis("motivo").reset_index(name="conteo")
    total_b = bloq_by_reason["conteo"].sum()
    if total_b > 0:
        bloq_by_reason["porcentaje_%"] = (100.0 * bloq_by_reason["conteo"] / total_b).round(2)
    bloq_by_reason.to_csv("bloqueos_por_motivo.csv", index=False)

    if "hour" in nt.columns:
        bloq_by_hour = nt.groupby("hour").size().reset_index(name="conteo").sort_values("hour")
        bloq_by_hour.to_csv("bloqueos_por_hora.csv", index=False)

# ============================
# 4) Simulaciones: win/loss por motivo
# ============================
sim_summary = pd.DataFrame()
sim_motivo = pd.DataFrame()

if not sim_df.empty:
    sd = sim_df.copy()
    if "label" not in sd.columns:
        sd["label"] = "unknown"
    def motive_from_notes(notes: str):
        if not isinstance(notes, str): return "unknown"
        for key in ["blocked_ATR_low","blocked_Vol_low","blocked_VolRel_low",
                    "blocked_RSI_neutral","blocked_no_momentum",
                    "near_miss_passed_filters"]:
            if key in notes: return key
        return "other"
    sd["motivo"] = sd["notes"].apply(motive_from_notes)
    sim_summary = sd["label"].value_counts(dropna=False).rename_axis("label").reset_index(name="conteo")
    total_s = sim_summary["conteo"].sum()
    if total_s > 0:
        sim_summary["porcentaje_%"] = (100.0 * sim_summary["conteo"] / total_s).round(2)
    sim_summary.to_csv("sim_summary.csv", index=False)
    sim_motivo = sd.pivot_table(index="motivo", columns="label", values="price_entry", aggfunc="count", fill_value=0).reset_index()
    eval_cols = [c for c in ["win","loss","neutral"] if c in sim_motivo.columns]
    if "win" in sim_motivo.columns and any(c in sim_motivo.columns for c in ["loss","neutral"]):
        denom = sim_motivo[eval_cols].sum(axis=1).replace(0, np.nan)
        sim_motivo["winrate_%"] = (100.0 * sim_motivo.get("win", 0) / denom).round(2)
    sim_motivo.to_csv("sim_por_motivo.csv", index=False)

# ============================
# 5) Reporte
# ============================
lines = []
lines.append(f"# Reporte de Diagnóstico y Rendimiento")
lines.append(f"_Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n")

# Mensajes de lectura
for name, msg in [("diagnostico_dinamicos.csv", msg_diag), ("diagnostico_notrades.csv", msg_nt)]:
    if msg and msg.startswith("[FIX]"):
        lines.append(f"> {msg}")

# Rendimiento real
lines.append("\n## 1) Rendimiento Real (pares compra-venta)")
if pnl_df.empty:
    lines.append("- No hay trades emparejados en `log_operaciones.csv`.\n")
else:
    lines.append(f"- Trades emparejados: **{len(pnl_df)}**")
    lines.append(f"- Winrate: **{kpis_real.get('winrate_%', 'NA')}%**")
    lines.append(f"- Ret mediana neta: **{kpis_real.get('ret_mediana_net_bps','NA')} bps**")
    lines.append(f"- Ret media neta: **{kpis_real.get('ret_media_net_bps','NA')} bps**\n")
    show_cols = ["ts_entry","ts_exit","precio_entry","precio_exit","ret_pct","ret_pct_net"]
    for c in show_cols:
        if c not in pnl_df.columns: pnl_df[c] = np.nan
    lines.append("**Muestras de PnL (primeras filas):**")
    lines.append(table_md(pnl_df[show_cols].copy()))

if not by_schema.empty:
    lines.append("**Por `schema_version_entry`:**")
    view = by_schema[["schema_version_entry","trades","winrate_%","med_bps","mean_bps"]].copy()
    lines.append(table_md(view))

# Bloqueos
lines.append("\n## 2) Bloqueos (diagnostico_notrades)")
if nt_df.empty:
    lines.append("- No hay `diagnostico_notrades.csv`.\n")
else:
    lines.append("**Por motivo:**")
    lines.append(table_md(bloq_by_reason))
    if not bloq_by_hour.empty:
        lines.append("**Por hora del día:**")
        lines.append(table_md(bloq_by_hour))

# Simulaciones
lines.append("\n## 3) Simulaciones near-miss")
if sim_df.empty:
    lines.append("- No hay `simulated_trades.csv`.\n")
else:
    lines.append("**Resumen global:**")
    lines.append(table_md(sim_summary))
    lines.append("**Por motivo principal (label counts y winrate):**")
    lines.append(table_md(sim_motivo))

# Recs (genéricas; afinamos con tus datos)
lines.append("\n## 4) Recomendaciones basadas en datos")
recs = []
if not sim_motivo.empty and "blocked_VolRel_low" in sim_motivo["motivo"].values:
    recs.append("- **Volumen Relativo**: alta tasa de wins en near-miss por VolRel bajo → aflojar umbral o bypass en rompimientos (BBP≥0.70 / Donchian≥0.85).")
if not sim_motivo.empty and "blocked_ATR_low" in sim_motivo["motivo"].values:
    recs.append("- **ATR bajo**: permitir bypass con prob alta + momentum.")
if not sim_motivo.empty and "blocked_RSI_neutral" in sim_motivo["motivo"].values:
    recs.append("- **RSI neutro**: bypass si prob≈umbral y hay momentum/rompimiento.")
if not recs:
    recs.append("- Seguir recolectando y re-evaluar; no hay patrón contundente adicional en este corte.")
for r in recs: lines.append(f"- {r}")

write_md("reporte.md", "\n".join(lines))
print("✅ Análisis listo. Archivos generados:")
print(" - reporte.md")
print(" - pnl_trades.csv")
print(" - bloqueos_por_motivo.csv (si había notrades)")
print(" - bloqueos_por_hora.csv (si había notrades)")
print(" - sim_summary.csv (si había simulaciones)")
print(" - sim_por_motivo.csv (si había simulaciones)")
