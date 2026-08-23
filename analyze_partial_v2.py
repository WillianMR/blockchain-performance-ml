"""
analyze_partial_v2.py
---------------------
Análise dos resultados parciais da simulação v2.4 (Bitcoin + Ethereum).
Gera:
  - Sumário estatístico CSV
  - Gráficos de throughput, stale rate, uncle rate
  - Treinamento ML (rápido) com métricas de desempenho
  - Tabelas LaTeX prontas para inserir na dissertação

Saída: output_v2/analysis/
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT  = Path(__file__).parent
OUT   = ROOT / "output_v2" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})
PALETTE = sns.color_palette("Set2", 8)

# ── Load data ──────────────────────────────────────────────────────────────────
print("Carregando dados...")
btc_cfg = pd.read_csv(ROOT / "output_v2" / "config_v2_bitcoin.csv")
btc_res = pd.read_csv(ROOT / "output_v2" / "results_v2_bitcoin.csv")
eth_cfg = pd.read_csv(ROOT / "output_v2" / "config_v2_ethereum.csv")
eth_res = pd.read_csv(ROOT / "output_v2" / "results_v2_ethereum.csv")

def merge_cfg_res(cfg, res):
    cfg = cfg.reset_index(drop=True)
    res = res.reset_index(drop=True)
    # drop duplicate cols
    dup = set(cfg.columns) & set(res.columns) - {"Simulator No. Run", "Model"}
    res2 = res.drop(columns=list(dup), errors="ignore")
    return pd.concat([cfg, res2.drop(columns=["Simulator No. Run","Model"], errors="ignore")], axis=1)

BTC = merge_cfg_res(btc_cfg, btc_res)
ETH = merge_cfg_res(eth_cfg, eth_res)

# Normalize column names
BTC["model_type"] = "Bitcoin"
ETH["model_type"] = "Ethereum"

print(f"  Bitcoin:  {len(BTC):,} cenários ({len(BTC)/5040*100:.1f}% de 5040)")
print(f"  Ethereum: {len(ETH):,} cenários ({len(ETH)/31875*100:.1f}% de 31875)")

# ──────────────────────────────────────────────────────────────────────────────
# SEÇÃO 1: SUMÁRIO ESTATÍSTICO
# ──────────────────────────────────────────────────────────────────────────────
print("\n[1] Sumário estatístico...")

btc_metrics = ["Transaction Throughput (Tx/secs)", "Stale Rate (%)",
               "Total No. of Blocks", "Total No of Transactions",
               "Avg. No. of Tx per block"]
eth_metrics = ["Transaction Throughput (Tx/secs)", "Stale Rate (%)", "Uncle Rate (%)",
               "Total No. of Blocks", "Total No of Transactions",
               "Avg. No. of Tx per block"]

stats_btc = BTC[btc_metrics].describe().T[["mean","std","min","50%","max"]]
stats_btc.columns = ["Média","DP","Mín","Mediana","Máx"]
stats_eth = ETH[eth_metrics].describe().T[["mean","std","min","50%","max"]]
stats_eth.columns = ["Média","DP","Mín","Mediana","Máx"]

stats_btc.to_csv(OUT / "stats_bitcoin.csv")
stats_eth.to_csv(OUT / "stats_ethereum.csv")

# ──────────────────────────────────────────────────────────────────────────────
# SEÇÃO 2: GRÁFICOS EXPLORATÓRIOS
# ──────────────────────────────────────────────────────────────────────────────
print("[2] Gráficos exploratórios...")

# ── Fig 1: Bitcoin — throughput por tx_rate e block_interval ──────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 2a) Throughput vs tx_rate (BTC)
ax = axes[0]
grp = BTC.groupby("Total No of Transactions Per Sec")["Transaction Throughput (Tx/secs)"]
means = grp.mean(); stds = grp.std()
ax.bar(means.index.astype(str), means.values, yerr=stds.values,
       color=PALETTE[0], capsize=4, edgecolor="white")
ax.set_xlabel("Taxa de transações (tx/s)")
ax.set_ylabel("Throughput médio (tx/s)")
ax.set_title("Bitcoin: Throughput × TPS")

# 2b) Throughput vs block interval (BTC)
ax = axes[1]
grp2 = BTC.groupby("Block Interval")["Transaction Throughput (Tx/secs)"]
means2 = grp2.mean(); stds2 = grp2.std()
ax.bar(means2.index.astype(str), means2.values, yerr=stds2.values,
       color=PALETTE[1], capsize=4, edgecolor="white")
ax.set_xlabel("Intervalo de bloco (s)")
ax.set_ylabel("Throughput médio (tx/s)")
ax.set_title("Bitcoin: Throughput × Intervalo")

# 2c) Stale Rate vs block interval (BTC)
ax = axes[2]
grp3 = BTC.groupby("Block Interval")["Stale Rate (%)"]
means3 = grp3.mean(); stds3 = grp3.std()
ax.bar(means3.index.astype(str), means3.values, yerr=stds3.values,
       color=PALETTE[2], capsize=4, edgecolor="white")
ax.set_xlabel("Intervalo de bloco (s)")
ax.set_ylabel("Stale Rate médio (%)")
ax.set_title("Bitcoin: Stale Rate × Intervalo")

plt.tight_layout()
fig.savefig(OUT / "btc_throughput_analysis.png", dpi=150)
plt.close()

# ── Fig 2: Ethereum — uncle rate, throughput, gas limit ───────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 2d) Uncle Rate vs bdelay (ETH)
ax = axes[0]
grp4 = ETH.groupby("Block Propagation Delay (s)")["Uncle Rate (%)"]
means4 = grp4.mean(); stds4 = grp4.std()
ax.bar(means4.index.astype(str), means4.values, yerr=stds4.values,
       color=PALETTE[0], capsize=4, edgecolor="white")
ax.set_xlabel("Delay de propagação (s)")
ax.set_ylabel("Uncle Rate médio (%)")
ax.set_title("Ethereum: Uncle Rate × Delay")

# 2e) Uncle Rate vs block interval (ETH)
ax = axes[1]
grp5 = ETH.groupby("Block Interval")["Uncle Rate (%)"]
means5 = grp5.mean(); stds5 = grp5.std()
ax.bar(means5.index.astype(str), means5.values, yerr=stds5.values,
       color=PALETTE[1], capsize=4, edgecolor="white")
ax.set_xlabel("Intervalo de bloco (s)")
ax.set_ylabel("Uncle Rate médio (%)")
ax.set_title("Ethereum: Uncle Rate × Intervalo")

# 2f) Throughput vs gas limit (ETH)
ax = axes[2]
grp6 = ETH.groupby("Gas Limit")["Transaction Throughput (Tx/secs)"]
means6 = grp6.mean(); stds6 = grp6.std()
labels6 = [f"{int(g//1e6)}M" for g in means6.index]
ax.bar(labels6, means6.values, yerr=stds6.values,
       color=PALETTE[3], capsize=4, edgecolor="white")
ax.set_xlabel("Gas Limit")
ax.set_ylabel("Throughput médio (tx/s)")
ax.set_title("Ethereum: Throughput × Gas Limit")

plt.tight_layout()
fig.savefig(OUT / "eth_uncle_throughput.png", dpi=150)
plt.close()

# ── Fig 3: Ethereum — heatmap uncle rate (bdelay × block interval) ────────────
fig, ax = plt.subplots(figsize=(9, 5))
pivot = ETH.groupby(["Block Propagation Delay (s)","Block Interval"])["Uncle Rate (%)"].mean().unstack()
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
            linewidths=0.5, cbar_kws={"label": "Uncle Rate (%)"})
ax.set_xlabel("Intervalo de bloco (s)")
ax.set_ylabel("Delay de propagação (s)")
ax.set_title("Ethereum: Uncle Rate médio (%) — Delay × Intervalo")
plt.tight_layout()
fig.savefig(OUT / "eth_uncle_heatmap.png", dpi=150)
plt.close()

# ── Fig 4: Ethereum — heatmap throughput (gas × tx_rate) ─────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
pivot2 = ETH.groupby(["Total No of Transactions Per Sec","Gas Limit"])["Transaction Throughput (Tx/secs)"].mean().unstack()
pivot2.columns = [f"{int(c//1e6)}M" for c in pivot2.columns]
sns.heatmap(pivot2, annot=True, fmt=".2f", cmap="Blues", ax=ax,
            linewidths=0.5, cbar_kws={"label": "Throughput (tx/s)"})
ax.set_xlabel("Gas Limit")
ax.set_ylabel("Taxa de transações (tx/s)")
ax.set_title("Ethereum: Throughput médio — TPS × Gas Limit")
plt.tight_layout()
fig.savefig(OUT / "eth_throughput_heatmap.png", dpi=150)
plt.close()

# ── Fig 5: Comparação BTC vs ETH — distribuição de throughput ────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(BTC["Transaction Throughput (Tx/secs)"], bins=40, color=PALETTE[0], edgecolor="white", alpha=0.85)
axes[0].set_title("Bitcoin: Distribuição de Throughput")
axes[0].set_xlabel("Throughput (tx/s)"); axes[0].set_ylabel("Frequência")
axes[1].hist(ETH["Transaction Throughput (Tx/secs)"], bins=40, color=PALETTE[1], edgecolor="white", alpha=0.85)
axes[1].set_title("Ethereum: Distribuição de Throughput")
axes[1].set_xlabel("Throughput (tx/s)"); axes[1].set_ylabel("Frequência")
plt.tight_layout()
fig.savefig(OUT / "throughput_distribution.png", dpi=150)
plt.close()

# ── Fig 6: BTC e ETH correlação features × métricas ─────────────────────────
# Mapeamento de nomes para português (rótulos do eixo do heatmap)
PT_RENAME = {
    "No. of Node":                      "Qtd. nós",
    "Total No of Transactions Per Sec": "TPS entrada",
    "Block Interval":                   "Intervalo bloco (s)",
    "Simulation Time":                  "Tempo simulação (s)",
    "Max Block Size":                   "Tam. máx. bloco",
    "Max Tx Size":                      "Tam. máx. Tx",
    "Transaction Throughput (Tx/secs)": "Throughput (tx/s)",
    "Stale Rate (%)":                   "Stale rate (%)",
    "Gas Limit":                        "Gas Limit",
    "Block Propagation Delay (s)":      "Delay propag. (s)",
    "Uncle Rate (%)":                   "Uncle rate (%)",
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
btc_feats = ["No. of Node","Total No of Transactions Per Sec",
             "Block Interval","Simulation Time","Max Block Size","Max Tx Size"]
btc_feats_avail = [c for c in btc_feats if c in BTC.columns]
corr_btc = BTC[btc_feats_avail + ["Transaction Throughput (Tx/secs)","Stale Rate (%)"]].corr()
corr_btc = corr_btc.rename(index=PT_RENAME, columns=PT_RENAME)
sns.heatmap(corr_btc, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            ax=axes[0], linewidths=0.3, square=True)
axes[0].set_title("Bitcoin: Matriz de Correlação")
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=40, ha="right", fontsize=7)
plt.setp(axes[0].yaxis.get_majorticklabels(), fontsize=7)

eth_feats = ["No. of Node","Total No of Transactions Per Sec","Gas Limit",
             "Block Propagation Delay (s)","Block Interval","Simulation Time"]
eth_feats_avail = [c for c in eth_feats if c in ETH.columns]
corr_eth = ETH[eth_feats_avail + ["Transaction Throughput (Tx/secs)","Uncle Rate (%)","Stale Rate (%)"]].corr()
corr_eth = corr_eth.rename(index=PT_RENAME, columns=PT_RENAME)
sns.heatmap(corr_eth, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            ax=axes[1], linewidths=0.3, square=True)
axes[1].set_title("Ethereum: Matriz de Correlação")
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=40, ha="right", fontsize=7)
plt.setp(axes[1].yaxis.get_majorticklabels(), fontsize=7)

plt.tight_layout()
fig.savefig(OUT / "correlation_matrix.png", dpi=150)
plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3: ML — TREINAMENTO RÁPIDO
# ──────────────────────────────────────────────────────────────────────────────
print("[3] Treinamento ML (rápido)...")

MODELS_ML = {
    "Ridge":         Ridge(alpha=1.0),
    "ElasticNet":    ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
    "KNN":           KNeighborsRegressor(n_neighbors=5),
    "RandomForest":  RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "ExtraTrees":    ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "GradientBoost": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

def run_ml_for_model(df, feature_cols, target_col, model_name_label):
    """Treina todos os modelos para um target e retorna resultados."""
    available = [c for c in feature_cols if c in df.columns]
    sub = df[available + [target_col]].dropna()
    if len(sub) < 30 or sub[target_col].std() < 1e-9:
        return []
    X = sub[available]
    y = sub[target_col]
    # encode categoricals
    for col in X.select_dtypes(include="object").columns:
        X = X.copy(); X[col] = LabelEncoder().fit_transform(X[col])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    rows = []
    for name, m in MODELS_ML.items():
        try:
            m.fit(X_tr, y_tr)
            yp = m.predict(X_te)
            r2   = round(r2_score(y_te, yp), 4)
            rmse = round(np.sqrt(mean_squared_error(y_te, yp)), 4)
            mae  = round(mean_absolute_error(y_te, yp), 4)
            # MAPE — guard against zero targets
            mask = np.abs(y_te) > 1e-9
            mape = round(mean_absolute_percentage_error(y_te[mask], yp[mask]) * 100, 2) if mask.sum() > 0 else float("nan")
            rows.append({"blockchain": model_name_label, "target": target_col,
                         "model": name, "r2": r2, "rmse": rmse, "mae": mae,
                         "mape_pct": mape, "n_samples": len(sub)})
        except Exception as ex:
            print(f"    ERRO {name}/{target_col}: {ex}")
    return rows

# Bitcoin
btc_targets = ["Transaction Throughput (Tx/secs)", "Total No of Transactions",
               "Avg. No. of Tx per block", "Total No. of Blocks", "Stale Rate (%)"]
btc_features = ["No. of Node","Total No of Transactions Per Sec","Max Block Size",
                "Max Tx Size","Min Tx Size","Block Interval","Simulation Time"]
ml_rows = []
for t in btc_targets:
    if t in BTC.columns:
        print(f"  BTC → {t}")
        ml_rows += run_ml_for_model(BTC, btc_features, t, "Bitcoin")

# Ethereum
eth_targets = ["Transaction Throughput (Tx/secs)", "Uncle Rate (%)", "Stale Rate (%)",
               "Total No of Transactions", "Avg. No. of Tx per block", "Total No. of Blocks"]
eth_features = ["No. of Node","Total No of Transactions Per Sec","Gas Limit",
                "Block Propagation Delay (s)","Block Interval","Simulation Time"]
for t in eth_targets:
    if t in ETH.columns:
        print(f"  ETH → {t}")
        ml_rows += run_ml_for_model(ETH, eth_features, t, "Ethereum")

ml_df = pd.DataFrame(ml_rows)
ml_df.to_csv(OUT / "ml_results_partial.csv", index=False)
print(f"  {len(ml_df)} combinações treinadas")

# ── Fig 7: Heatmap R² — ML partial ───────────────────────────────────────────
if not ml_df.empty:
    for blockchain in ["Bitcoin", "Ethereum"]:
        sub = ml_df[ml_df["blockchain"]==blockchain]
        if sub.empty: continue
        # Best R² per model × target
        pivot_r2 = sub.groupby(["model","target"])["r2"].max().unstack(fill_value=np.nan)
        fig, ax = plt.subplots(figsize=(max(8, len(pivot_r2.columns)*1.2+2),
                                        max(4, len(pivot_r2)*0.8+1.5)))
        # short target names
        short = {t: t.replace("Transaction Throughput (Tx/secs)","Throughput")
                   .replace("Total No of Transactions","Total Tx")
                   .replace("Avg. No. of Tx per block","Tx/bloco")
                   .replace("Total No. of Blocks","N. Blocos")
                   .replace("Stale Rate (%)","Stale Rate")
                   .replace("Uncle Rate (%)","Uncle Rate")
                 for t in pivot_r2.columns}
        pivot_r2 = pivot_r2.rename(columns=short)
        mask = pivot_r2.isna()
        sns.heatmap(pivot_r2, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                    ax=ax, linewidths=0.5, mask=mask, cbar_kws={"label": "R²"})
        ax.set_title(f"{blockchain}: R² por Modelo e Métrica (dados parciais v2)")
        ax.set_xlabel(""); ax.set_ylabel("")
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right")
        plt.tight_layout()
        fig.savefig(OUT / f"heatmap_r2_{blockchain.lower()}.png", dpi=150)
        plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# SEÇÃO 4: TABELAS LaTeX
# ──────────────────────────────────────────────────────────────────────────────
print("[4] Gerando tabelas LaTeX...")

def float_fmt(x, dec=3):
    if pd.isna(x): return "--"
    return f"{x:.{dec}f}"

# ── Tabela 1: Sumário estatístico BTC ─────────────────────────────────────────
short_btc = {
    "Transaction Throughput (Tx/secs)": "Throughput (tx/s)",
    "Stale Rate (%)": "Stale Rate (\\%)",
    "Total No. of Blocks": "Total de Blocos",
    "Total No of Transactions": "Total de Transações",
    "Avg. No. of Tx per block": "Tx por Bloco (média)",
}
rows_btc_stat = []
for orig, label in short_btc.items():
    if orig not in BTC.columns: continue
    s = BTC[orig]
    rows_btc_stat.append(
        f"    {label} & {float_fmt(s.min())} & {float_fmt(s.mean())} "
        f"& {float_fmt(s.median())} & {float_fmt(s.max())} & {float_fmt(s.std())} \\\\"
    )

tab_btc_stat = r"""
\begin{table}[htbp]
\centering
\caption{Sumário estatístico das métricas de saída -- Bitcoin (resultados parciais, """ + f"{len(BTC):,}" + r""" cenários).}
\label{tab:stats_bitcoin_v2}
\begin{tabular}{lrrrrr}
\hline
\textbf{Métrica} & \textbf{Mín} & \textbf{Média} & \textbf{Mediana} & \textbf{Máx} & \textbf{DP} \\
\hline
""" + "\n".join(rows_btc_stat) + r"""
\hline
\end{tabular}
\source{Elaborado pelo autor.}
\end{table}
"""

# ── Tabela 2: Sumário estatístico ETH ─────────────────────────────────────────
short_eth = {
    "Transaction Throughput (Tx/secs)": "Throughput (tx/s)",
    "Stale Rate (%)": "Stale Rate (\\%)",
    "Uncle Rate (%)": "Uncle Rate (\\%)",
    "Total No. of Blocks": "Total de Blocos",
    "Total No of Transactions": "Total de Transações",
    "Avg. No. of Tx per block": "Tx por Bloco (média)",
}
rows_eth_stat = []
for orig, label in short_eth.items():
    if orig not in ETH.columns: continue
    s = ETH[orig]
    rows_eth_stat.append(
        f"    {label} & {float_fmt(s.min())} & {float_fmt(s.mean())} "
        f"& {float_fmt(s.median())} & {float_fmt(s.max())} & {float_fmt(s.std())} \\\\"
    )

tab_eth_stat = r"""
\begin{table}[htbp]
\centering
\caption{Sumário estatístico das métricas de saída -- Ethereum (resultados parciais, """ + f"{len(ETH):,}" + r""" cenários).}
\label{tab:stats_ethereum_v2}
\begin{tabular}{lrrrrr}
\hline
\textbf{Métrica} & \textbf{Mín} & \textbf{Média} & \textbf{Mediana} & \textbf{Máx} & \textbf{DP} \\
\hline
""" + "\n".join(rows_eth_stat) + r"""
\hline
\end{tabular}
\source{Elaborado pelo autor.}
\end{table}
"""

# ── Tabela 3: ML results — melhor R² por target ───────────────────────────────
tab_ml_lines = []
if not ml_df.empty:
    best = ml_df.loc[ml_df.groupby(["blockchain","target"])["r2"].idxmax()].copy()
    best = best.sort_values(["blockchain","r2"], ascending=[True, False])
    prev_bc = None
    for _, row in best.iterrows():
        bc = row["blockchain"]
        prefix = f"\\multirow{{...}}{{*}}{{{bc}}}" if bc != prev_bc else ""
        t_short = (row["target"]
                   .replace("Transaction Throughput (Tx/secs)","Throughput (tx/s)")
                   .replace("Total No of Transactions","Total de Tx")
                   .replace("Avg. No. of Tx per block","Tx/bloco (média)")
                   .replace("Total No. of Blocks","Total de Blocos")
                   .replace("Stale Rate (%)","Stale Rate (\\%)")
                   .replace("Uncle Rate (%)","Uncle Rate (\\%)"))
        r2_str = f"\\textbf{{{row['r2']:.4f}}}" if row["r2"] >= 0.9 else f"{row['r2']:.4f}"
        tab_ml_lines.append(
            f"    {bc if bc != prev_bc else ''} & {t_short} & {row['model']} "
            f"& {r2_str} & {row['rmse']:.2f} & {row['mae']:.2f} \\\\"
        )
        prev_bc = bc

tab_ml = r"""
\begin{table}[htbp]
\centering
\caption{Melhor modelo por métrica-alvo -- dados parciais v2 (""" + f"n_{{BTC}}={len(BTC):,},\\;n_{{ETH}}={len(ETH):,}" + r""").}
\label{tab:best_ml_v2}
\begin{tabular}{llllrr}
\hline
\textbf{Modelo} & \textbf{Métrica} & \textbf{Algoritmo} & \textbf{R²} & \textbf{RMSE} & \textbf{MAE} \\
\hline
""" + "\n".join(tab_ml_lines) + r"""
\hline
\end{tabular}
\source{Elaborado pelo autor.}
\end{table}
"""

# ── Tabela 4: Correlações ─────────────────────────────────────────────────────
corr_btc_tp = BTC[btc_features + ["Transaction Throughput (Tx/secs)"]].corr()["Transaction Throughput (Tx/secs)"].drop("Transaction Throughput (Tx/secs)")
corr_eth_tp = ETH[eth_features + ["Transaction Throughput (Tx/secs)"]].corr()["Transaction Throughput (Tx/secs)"].drop("Transaction Throughput (Tx/secs)")
corr_eth_ur = ETH[eth_features + ["Uncle Rate (%)"]].corr()["Uncle Rate (%)"].drop("Uncle Rate (%)")

tab_corr_lines = []
feat_labels = {
    "No. of Node": "N. de Nós",
    "Total No of Transactions Per Sec": "Taxa de Tx (tx/s)",
    "Max Block Size": "Tamanho do Bloco (MB)",
    "Max Tx Size": "Tam. Tx Máx (MB)",
    "Min Tx Size": "Tam. Tx Mín (MB)",
    "Gas Limit": "Gas Limit",
    "Block Propagation Delay (s)": "Delay de Propagação (s)",
    "Block Interval": "Intervalo de Bloco (s)",
    "Simulation Time": "Tempo de Simulação (s)",
}
for feat in btc_features:
    if feat not in corr_btc_tp.index: continue
    label = feat_labels.get(feat, feat)
    tab_corr_lines.append(
        f"    {label} & {corr_btc_tp.get(feat, float('nan')):.3f} & -- & -- \\\\"
    )
tab_corr_lines.append("    \\hline")
for feat in eth_features:
    if feat not in corr_eth_tp.index: continue
    label = feat_labels.get(feat, feat)
    vtp = corr_eth_tp.get(feat, float("nan"))
    vur = corr_eth_ur.get(feat, float("nan"))
    tab_corr_lines.append(
        f"    {label} & -- & {float_fmt(vtp,3)} & {float_fmt(vur,3)} \\\\"
    )

tab_corr = r"""
\begin{table}[htbp]
\centering
\caption{Coeficientes de correlação de Pearson entre parâmetros de entrada e métricas-alvo (dados parciais v2).}
\label{tab:correlacoes_v2}
\begin{tabular}{lrrr}
\hline
\textbf{Parâmetro} & \textbf{BTC Throughput} & \textbf{ETH Throughput} & \textbf{ETH Uncle Rate} \\
\hline
""" + "\n".join(tab_corr_lines) + r"""
\hline
\end{tabular}
\source{Elaborado pelo autor.}
\end{table}
"""

# ── Salvar tabelas ─────────────────────────────────────────────────────────────
(OUT / "tab_stats_bitcoin.tex").write_text(tab_btc_stat, encoding="utf-8")
(OUT / "tab_stats_ethereum.tex").write_text(tab_eth_stat, encoding="utf-8")
(OUT / "tab_ml_best_partial.tex").write_text(tab_ml, encoding="utf-8")
(OUT / "tab_correlacoes.tex").write_text(tab_corr, encoding="utf-8")

# ──────────────────────────────────────────────────────────────────────────────
print("\n=== ANÁLISE CONCLUÍDA ===")
print(f"Saída em: {OUT}")
print("Arquivos gerados:")
for f in sorted(OUT.iterdir()):
    size = f.stat().st_size
    print(f"  {f.name:45s} {size:>7,} bytes")

# Print key ML results
if not ml_df.empty:
    print("\n--- Melhores R² (parcial v2) ---")
    best_summary = ml_df.loc[ml_df.groupby(["blockchain","target"])["r2"].idxmax()]
    for _, row in best_summary.sort_values(["blockchain","r2"],ascending=[True,False]).iterrows():
        print(f"  [{row['blockchain']:8s}] {row['target']:45s} {row['model']:15s} R²={row['r2']:.4f}")
