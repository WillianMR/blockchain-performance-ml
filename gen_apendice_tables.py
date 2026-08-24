"""
gen_apendice_tables.py
Gera o conteúdo LaTeX atualizado para as longtables do Apêndice A
a partir dos resultados do pipeline final (ml_results_final.csv).
"""
import pandas as pd
import numpy as np
from pathlib import Path

CSV = Path("output_v2/analysis/pipeline_final/ml_results_final.csv")
OUT = Path("C:/Users/wmrod/Downloads/diss_correcoes_banca/tex/apendice_a.tex")

df = pd.read_csv(CSV)

# Mapeamento de nomes de métricas para PT-BR
TARGET_PT = {
    "Throughput": "Throughput (tx/s)",
    "Total Blocos": "Total de Blocos",
    "Total Tx": "Total de Transações",
    "Tx/Bloco": "Tx por Bloco",
    "Stale Rate": "Stale Rate (\\%) -- MAPE não reportado (excesso de zeros).",
    "Uncle Rate": "Uncle Rate (\\%) -- MAPE não reportado (excesso de zeros).",
}
# Ordem das métricas
TARGET_ORDER_BTC = ["Total Blocos","Throughput","Total Tx","Tx/Bloco","Stale Rate"]
TARGET_ORDER_ETH = ["Total Blocos","Throughput","Total Tx","Tx/Bloco","Uncle Rate","Stale Rate"]
ZERO_MAPE = {"Stale Rate","Uncle Rate"}

def fmt_float(val, decimals=4):
    """Formato BR: vírgula decimal."""
    if pd.isna(val):
        return "n/a"
    return f"{val:.{decimals}f}".replace(".", ",")

def fmt_big(val):
    """Para RMSE/MAE grandes (Total Tx), sem casas desnecessárias."""
    if pd.isna(val):
        return "n/a"
    if abs(val) >= 10000:
        return f"{val:,.0f}".replace(",", ".")
    elif abs(val) >= 100:
        return f"{val:.2f}".replace(".", ",")
    else:
        return f"{val:.4f}".replace(".", ",")

def build_section(sub, target_order, zero_mape_targets):
    """Gera o corpo LaTeX de uma blockchain (BTC ou ETH)."""
    lines = []
    for tgt in target_order:
        tgt_sub = sub[sub["target"] == tgt].copy()
        if tgt_sub.empty:
            continue
        best_r2 = tgt_sub["r2_mean"].max()
        # Título da seção de métrica
        label = TARGET_PT.get(tgt, tgt)
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\small\\textit{{{label}}}}} \\\\[0.2ex]")
        # Linhas por algoritmo (ordem alfabética)
        for _, row in tgt_sub.sort_values("algorithm").iterrows():
            algo = row["algorithm"]
            r2 = float(row["r2_mean"])
            dp = float(row["r2_std"])
            rmse = float(row["rmse_mean"])
            mae = float(row["mae_mean"])
            mape_raw = row["mape_mean"]
            is_best = abs(r2 - best_r2) < 1e-6
            bold = is_best

            r2_str = fmt_float(r2, 4)
            dp_str = fmt_float(dp, 4)
            rmse_str = fmt_big(rmse)
            mae_str = fmt_big(mae)
            if tgt in zero_mape_targets or pd.isna(mape_raw) or float(mape_raw) > 500:
                mape_str = "n/a"
            else:
                mape_str = fmt_float(float(mape_raw), 2)

            if bold:
                line = (f"\\textbf{{{algo}}} & "
                        f"\\textbf{{{r2_str}}} & {dp_str} & "
                        f"{rmse_str} & {mae_str} & {mape_str} \\\\")
            else:
                line = (f"{algo} & {r2_str} & {dp_str} & "
                        f"{rmse_str} & {mae_str} & {mape_str} \\\\")
            lines.append(line)
        lines.append("\\midrule")
        lines.append("")
    return lines

# --- Ler texto atual do apêndice para preservar header/footer LaTeX ---
orig = OUT.read_text(encoding="utf-8")

# Marcadores para substituição
BTC_START = "% ── Total Blocos ───────────────────────────────────────────────────────────"
BTC_END   = "\\end{longtable}\n\\endgroup\n\n\\vspace{1.5em}"
ETH_SECTION_HEADER = "% ═══════════════════════════════════════════════════════════════════════════════\n%  ETHEREUM"

btc_df = df[df["blockchain"] == "Bitcoin"]
eth_df = df[df["blockchain"] == "Ethereum"]

# Gerar conteúdo BTC
btc_lines = build_section(btc_df, TARGET_ORDER_BTC, ZERO_MAPE)
btc_block = "\n".join(btc_lines)

# Gerar conteúdo ETH (só se tiver resultados ETH)
if len(eth_df) > 0:
    eth_lines = build_section(eth_df, TARGET_ORDER_ETH, ZERO_MAPE)
    eth_block = "\n".join(eth_lines)
else:
    eth_block = None
    print("ETH ainda sem resultados — apenas BTC será atualizado.")

# Substituir no texto original
# Encontrar posição do bloco BTC
idx_btc_start = orig.find(BTC_START)
idx_btc_end   = orig.find("\\end{longtable}\n\\endgroup", idx_btc_start)
if idx_btc_start < 0 or idx_btc_end < 0:
    # Tentar variante com linha extra
    idx_btc_end = orig.find("\\end{longtable}\n\n\\endgroup", idx_btc_start)
    suffix = "\\end{longtable}\n\n\\endgroup"
else:
    suffix = "\\end{longtable}\n\\endgroup"

if idx_btc_start < 0:
    print("ERRO: marcador BTC não encontrado no arquivo!")
else:
    new_btc = f"% ── Total Blocos ───────────────────────────────────────────────────────────\n{btc_block}\n"
    orig = orig[:idx_btc_start] + new_btc + orig[idx_btc_end:]
    print(f"BTC atualizado: {len(btc_lines)} linhas geradas.")

if eth_block:
    # Encontrar bloco ETH — buscar APÓS o separador ETH
    idx_eth_sep = orig.find("%  ETHEREUM")
    if idx_eth_sep < 0:
        print("ERRO: marcador ETH não encontrado!")
    else:
        # Encontrar início do conteúdo ETH (após o header da longtable)
        eth_content_marker = "% ── Total Blocos"
        idx_eth_data_start = orig.find(eth_content_marker, idx_eth_sep)
        idx_eth_data_end   = orig.find("\\end{longtable}", idx_eth_data_start)
        if idx_eth_data_start < 0 or idx_eth_data_end < 0:
            print("ERRO: não encontrei os blocos ETH para substituição")
        else:
            new_eth = f"% ── Total Blocos\n{eth_block}\n"
            orig = orig[:idx_eth_data_start] + new_eth + orig[idx_eth_data_end:]
            print(f"ETH atualizado: {len(eth_lines)} linhas geradas.")

OUT.write_text(orig, encoding="utf-8")
print(f"\nApêndice atualizado em: {OUT}")
print("Pronto! Verifique o arquivo .tex gerado.")
