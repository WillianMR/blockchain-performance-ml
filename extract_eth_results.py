"""
extract_eth_results.py
Extrai os resultados ETH finais do CSV e imprime:
  1) Linhas LaTeX para tab:best_per_col_v2 (ETH rows)
  2) Linhas LaTeX para tab:model_ranking_eth_v2
  3) Valores para o texto narrativo (enumerate ETH)
  4) Valores para o parágrafo de comparação de algoritmos
"""
import pandas as pd
import numpy as np
from pathlib import Path

CSV = Path("output_v2/analysis/pipeline_final/ml_results_final.csv")

df = pd.read_csv(CSV)
eth = df[df["blockchain"] == "Ethereum"].copy()

if eth.empty:
    print("ERRO: sem dados ETH no CSV!")
    exit(1)

eth_count = len(eth)
print(f"ETH rows no CSV: {eth_count} / 66")

# Mapeamento de métricas
TARGET_PT = {
    "Total Blocos":  "Total de Blocos",
    "Total Tx":      "Total de Transações",
    "Tx/Bloco":      "Tx por Bloco (média)",
    "Throughput":    "Throughput (tx/s)",
    "Stale Rate":    "Stale Rate (\\%)",
    "Uncle Rate":    "Uncle Rate (\\%)",
}
ZERO_MAPE = {"Stale Rate", "Uncle Rate"}
TARGET_ORDER = ["Total Blocos", "Total Tx", "Tx/Bloco", "Throughput", "Stale Rate", "Uncle Rate"]
ALGO_FAMILY = {
    "CatBoost":         "\\textit{Tree ensembles}",
    "ExtraTrees":       "\\textit{Tree ensembles}",
    "RandomForest":     "\\textit{Tree ensembles}",
    "LightGBM":         "\\textit{Tree ensembles}",
    "XGBoost":          "\\textit{Tree ensembles}",
    "MLP":              "Rede Neural",
    "KNN":              "Baseado em instância/kernel",
    "SVR":              "Baseado em instância/kernel",
    "ElasticNet":       "Linear",
    "Ridge":            "Linear",
    "LinearRegression": "Linear",
}

def fmt(v, d=4):
    return f"{v:.{d}f}".replace(".", ",")

def fmt_mape(v):
    if pd.isna(v) or v > 500:
        return "n/a"
    return fmt(v, 1)

# ─── 1. Melhor por métrica ────────────────────────────────────────────────────
print("\n" + "="*70)
print("LINHAS LaTeX para tab:best_per_col_v2 (ETH rows):")
print("="*70)

eth_best = {}
for tgt in TARGET_ORDER:
    sub = eth[eth["target"] == tgt]
    if sub.empty:
        print(f"  !! {tgt}: sem dados ainda")
        continue
    best_idx = sub["r2_mean"].idxmax()
    best = sub.loc[best_idx]
    r2     = float(best["r2_mean"])
    dp     = float(best["r2_std"])
    mape   = best["mape_mean"]
    algo   = best["algorithm"]
    mape_str = "n/a" if tgt in ZERO_MAPE else fmt_mape(float(mape))

    # Detectar empates dentro de 0.0001
    tied = sub[abs(sub["r2_mean"] - r2) < 1e-4]
    tie_note = ""
    if len(tied) > 1:
        tie_algos = sorted(tied["algorithm"].tolist())
        tie_note = f"  % EMPATE: {', '.join(tie_algos)}"

    # Para Total Blocos: dagger se empate
    dagger = "$^\\dagger$" if tgt == "Total Blocos" and len(tied) > 1 else ""
    r2_fmt = f"\\textbf{{{fmt(r2)}}}" if tgt != "Stale Rate" else fmt(r2)
    print(f"Ethereum & {TARGET_PT[tgt]:30s} & {algo}{dagger:20s} & {r2_fmt} & {fmt(dp)} & {mape_str} \\\\ \\hline{tie_note}")
    eth_best[tgt] = {"algo": algo, "r2": r2, "dp": dp, "mape_str": mape_str, "tied": tied}

# ─── 2. Ranking por algoritmo ─────────────────────────────────────────────────
print("\n" + "="*70)
print("LINHAS LaTeX para tab:model_ranking_eth_v2 (todos 6 targets incluindo stale+uncle):")
print("="*70)

# Média incluindo stale rate e uncle rate (como na tabela atual)
avg_all = eth.groupby("algorithm")["r2_mean"].mean().sort_values(ascending=False)
best_avg = avg_all.max()

algo_order = ["CatBoost","LightGBM","RandomForest","ExtraTrees","XGBoost","MLP","KNN","SVR","ElasticNet","LinearRegression","Ridge"]
for algo in algo_order:
    if algo not in avg_all.index:
        print(f"  !! {algo}: sem dados")
        continue
    val = avg_all[algo]
    bold = abs(val - best_avg) < 1e-4
    val_str = f"\\textbf{{{fmt(val)}}}" if bold else fmt(val)
    print(f"  {algo:20s}: {val_str}")

# ─── 3. Valores para texto narrativo ──────────────────────────────────────────
print("\n" + "="*70)
print("VALORES para texto narrativo (enumerate ETH):")
print("="*70)

for tgt in TARGET_ORDER:
    sub = eth[eth["target"] == tgt]
    if sub.empty:
        print(f"  {tgt}: SEM DADOS")
        continue
    best_row = sub.loc[sub["r2_mean"].idxmax()]
    r2   = float(best_row["r2_mean"])
    algo = best_row["algorithm"]
    mape = best_row["mape_mean"]
    mape_s = "n/a" if tgt in ZERO_MAPE else f"{float(mape):.1f}%"
    print(f"  {tgt}: R²={fmt(r2)} ({algo}) MAPE={mape_s}")

# ─── 4. Parágrafo de comparação de algoritmos ─────────────────────────────────
print("\n" + "="*70)
print("VALORES para parágrafo de comparação ETH (linha ~447):")
print("="*70)
for algo in ["CatBoost","LightGBM","RandomForest","ExtraTrees","XGBoost","MLP","KNN","SVR"]:
    if algo in avg_all.index:
        print(f"  {algo}: R² médio = {fmt(avg_all[algo])}")

# ─── 5. SVR e XGBoost em Total Tx ─────────────────────────────────────────────
print("\n" + "="*70)
print("SVR e XGBoost em Total Tx (para caption do heatmap / texto):")
print("="*70)
tx = eth[eth["target"] == "Total Tx"]
if not tx.empty:
    for algo in ["SVR", "XGBoost"]:
        r = tx[tx["algorithm"] == algo]
        if not r.empty:
            print(f"  {algo}: R²={fmt(float(r['r2_mean'].values[0]))}")

print("\nFIM.")
