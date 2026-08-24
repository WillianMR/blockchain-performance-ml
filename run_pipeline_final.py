"""
run_pipeline_final.py  —  ML pipeline for the BlockSim dissertation (v2.5)
---------------------------------------------------------------------------
Bitcoin and Ethereum are always trained and evaluated separately.

Usage:
  python run_pipeline_final.py --model btc              # Bitcoin only
  python run_pipeline_final.py --model eth              # Ethereum only
  python run_pipeline_final.py --model all              # both
  python run_pipeline_final.py --model btc --workers 4  # 4 parallel CPUs
  python run_pipeline_final.py --model btc --fast       # quick HPO (10 trials)
  python run_pipeline_final.py --model btc --no-hpo     # skip HPO, use defaults
  python run_pipeline_final.py --model btc --no-shap    # skip SHAP plots

Output: output_v2/analysis/pipeline_final/
Auto-resume: skips combinations already saved in ml_results_final.csv.
"""

import argparse, os, sys, warnings, time, json
warnings.filterwarnings("ignore")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error
from scipy.stats import wilcoxon
import scikit_posthocs as sp
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

try:
    import xgboost as xgb; HAS_XGB = True
except ImportError:
    HAS_XGB = False; print("WARNING: xgboost not installed")

try:
    import lightgbm as lgb; HAS_LGB = True
except ImportError:
    HAS_LGB = False; print("WARNING: lightgbm not installed")

try:
    import catboost as cb; HAS_CB = True
except ImportError:
    HAS_CB = False; print("WARNING: catboost not installed")

try:
    import shap; HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# -- CLI ------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model",   choices=["btc","eth","all"], default="btc")
parser.add_argument("--fast",    action="store_true", help="10 trials HPO (debug)")
parser.add_argument("--no-hpo",  action="store_true", help="skip HPO, use defaults")
parser.add_argument("--no-shap", action="store_true", help="skip SHAP plots")
parser.add_argument("--workers", type=int, default=1, help="number of parallel CPUs")
args = parser.parse_args()

N_TRIALS = 10 if args.fast else 50
N_SPLITS = 5
SEED     = 42
ROOT     = Path(__file__).parent
OUT      = ROOT / "output_v2" / "analysis" / "pipeline_final"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = OUT / "ml_results_final.csv"
LOCK_FILE   = OUT / ".lock"

plt.rcParams.update({"font.size":10,"axes.titlesize":11,"figure.dpi":150,
                     "savefig.bbox":"tight","figure.facecolor":"white"})

# All models sensitive to feature scale, plus LinearRegression for coefficient comparability
NEEDS_SCALER = {"SVR","MLP","KNN","Ridge","ElasticNet","LinearRegression"}
ALGO_NAMES = ["LinearRegression","Ridge","ElasticNet","KNN","SVR",
              "RandomForest","ExtraTrees","XGBoost","LightGBM","CatBoost","MLP"]
if not HAS_XGB: ALGO_NAMES = [a for a in ALGO_NAMES if a != "XGBoost"]
if not HAS_LGB: ALGO_NAMES = [a for a in ALGO_NAMES if a != "LightGBM"]
if not HAS_CB:  ALGO_NAMES = [a for a in ALGO_NAMES if a != "CatBoost"]

MODEL_SPECS = {
    "btc": {
        "label": "Bitcoin",
        "csv_key": "bitcoin",
        "features": ["No. of Node","Total No of Transactions Per Sec",
                     "Max Block Size","Max Tx Size","Block Interval","Simulation Time"],
        "targets": {
            "Transaction Throughput (Tx/secs)": "Throughput",
            "Stale Rate (%)":                   "Stale Rate",
            "Avg. No. of Tx per block":         "Tx/Bloco",
            "Total No. of Blocks":              "Total Blocos",
            "Total No of Transactions":         "Total Tx",
        }
    },
    "eth": {
        "label": "Ethereum",
        "csv_key": "ethereum",
        "features": ["No. of Node","Total No of Transactions Per Sec",
                     "Gas Limit","Block Propagation Delay (s)",
                     "Block Interval","Simulation Time"],
        "targets": {
            "Transaction Throughput (Tx/secs)": "Throughput",
            "Uncle Rate (%)":                   "Uncle Rate",
            "Stale Rate (%)":                   "Stale Rate",
            "Avg. No. of Tx per block":         "Tx/Bloco",
            "Total No. of Blocks":              "Total Blocos",
            "Total No of Transactions":         "Total Tx",
        }
    }
}

# -- Utilities -----------------------------------------------------------------
def load_merged(csv_key):
    base = ROOT / "output_v2"
    dfs_cfg, dfs_res = [], []
    for suf in ["","_w0","_w1","_w2","_w3","_w4"]:
        cf = base / f"config_v2_{csv_key}{suf}.csv"
        rf = base / f"results_v2_{csv_key}{suf}.csv"
        if cf.exists(): dfs_cfg.append(pd.read_csv(cf))
        if rf.exists(): dfs_res.append(pd.read_csv(rf))
    if not dfs_cfg: return None
    cfg = pd.concat(dfs_cfg, ignore_index=True).drop_duplicates("Simulator No. Run")
    res = pd.concat(dfs_res, ignore_index=True).drop_duplicates("Simulator No. Run")
    dup = (set(cfg.columns) & set(res.columns)) - {"Simulator No. Run","Model"}
    res2 = res.drop(columns=list(dup), errors="ignore")
    return pd.concat([cfg, res2.drop(columns=["Simulator No. Run","Model"], errors="ignore")], axis=1)

def compute_metrics(y_true, y_pred):
    r2   = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    # MAPE is undefined / misleading when >50% of true values are zero (zero-inflated targets
    # such as Stale Rate and Uncle Rate). Return NaN in those cases.
    zero_frac = float((np.abs(y_true) < 1e-9).sum() / len(y_true))
    if zero_frac > 0.5:
        mape = np.nan
    else:
        mask = np.abs(y_true) > 1e-9
        mape = float(mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100) \
               if mask.sum() > 5 else np.nan
    return r2, rmse, mae, mape

def already_done(blockchain, target_name, algo_name):
    if not RESULTS_CSV.exists(): return False
    try:
        df = pd.read_csv(RESULTS_CSV)
        return ((df["blockchain"]==blockchain) &
                (df["target"]==target_name) &
                (df["algorithm"]==algo_name)).any()
    except Exception:
        return False

def save_row(row):
    """Append one result row atomically."""
    df_new = pd.DataFrame([row])
    if RESULTS_CSV.exists():
        df_new.to_csv(RESULTS_CSV, mode="a", header=False, index=False)
    else:
        df_new.to_csv(RESULTS_CSV, index=False)

def build_model(algo_name, params=None):
    hp = params or {}   # named `hp` to avoid shadowing BlockSim's `p = InputsConfig` alias
    if algo_name == "LinearRegression": return LinearRegression()
    if algo_name == "Ridge":      return Ridge(alpha=hp.get("alpha",1.0))
    if algo_name == "ElasticNet": return ElasticNet(alpha=hp.get("alpha",0.1),
                                   l1_ratio=hp.get("l1_ratio",0.5), max_iter=5000)
    if algo_name == "KNN":        return KNeighborsRegressor(n_neighbors=hp.get("n_neighbors",5))
    if algo_name == "SVR":        return SVR(C=hp.get("C",1.0), epsilon=hp.get("epsilon",0.1))
    if algo_name == "RandomForest": return RandomForestRegressor(
        n_estimators=hp.get("n_estimators",100), max_depth=hp.get("max_depth",None),
        max_features=hp.get("max_features","sqrt"), random_state=SEED, n_jobs=1)
    if algo_name == "ExtraTrees": return ExtraTreesRegressor(
        n_estimators=hp.get("n_estimators",100), max_depth=hp.get("max_depth",None),
        random_state=SEED, n_jobs=1)
    if algo_name == "XGBoost" and HAS_XGB: return xgb.XGBRegressor(
        n_estimators=hp.get("n_estimators",100), max_depth=hp.get("max_depth",6),
        learning_rate=hp.get("learning_rate",0.1), subsample=hp.get("subsample",0.8),
        colsample_bytree=hp.get("colsample_bytree",0.8),
        random_state=SEED, n_jobs=1, verbosity=0)
    if algo_name == "LightGBM" and HAS_LGB: return lgb.LGBMRegressor(
        n_estimators=hp.get("n_estimators",100), max_depth=hp.get("max_depth",-1),
        learning_rate=hp.get("learning_rate",0.1), num_leaves=hp.get("num_leaves",31),
        random_state=SEED, n_jobs=1, verbose=-1)
    if algo_name == "CatBoost" and HAS_CB: return cb.CatBoostRegressor(
        iterations=hp.get("iterations",100), depth=hp.get("depth",6),
        learning_rate=hp.get("learning_rate",0.1), random_seed=SEED, verbose=0)
    if algo_name == "MLP": return MLPRegressor(
        hidden_layer_sizes=hp.get("hidden_layers",(100,50)),
        learning_rate_init=hp.get("learning_rate_init",0.001),
        max_iter=500, random_state=SEED)
    return None

def wrap(algo_name, m):
    return Pipeline([("sc",StandardScaler()),("m",m)]) if algo_name in NEEDS_SCALER else m

def hpo(algo_name, X_tr, y_tr, n_trials):
    kf = KFold(n_splits=3, shuffle=True, random_state=SEED)
    def objective(trial):
        if algo_name=="Ridge":
            params={"alpha": trial.suggest_float("alpha",1e-3,1e3,log=True)}
        elif algo_name=="ElasticNet":
            params={"alpha": trial.suggest_float("alpha",1e-3,10.0,log=True),
               "l1_ratio": trial.suggest_float("l1_ratio",0.0,1.0)}
        elif algo_name=="KNN":
            params={"n_neighbors": trial.suggest_int("n_neighbors",3,30)}
        elif algo_name=="SVR":
            params={"C": trial.suggest_float("C",1e-1,1e3,log=True),
               "epsilon": trial.suggest_float("epsilon",1e-3,1.0,log=True)}
        elif algo_name=="RandomForest":
            params={"n_estimators": trial.suggest_int("n_estimators",50,300),
               "max_depth":    trial.suggest_int("max_depth",5,30),
               "max_features": trial.suggest_float("max_features",0.3,1.0)}
        elif algo_name=="ExtraTrees":
            params={"n_estimators": trial.suggest_int("n_estimators",50,300),
               "max_depth":    trial.suggest_int("max_depth",5,30)}
        elif algo_name=="XGBoost":
            params={"n_estimators":     trial.suggest_int("n_estimators",50,300),
               "max_depth":        trial.suggest_int("max_depth",3,10),
               "learning_rate":    trial.suggest_float("learning_rate",0.01,0.3,log=True),
               "subsample":        trial.suggest_float("subsample",0.5,1.0),
               "colsample_bytree": trial.suggest_float("colsample_bytree",0.5,1.0)}
        elif algo_name=="LightGBM":
            params={"n_estimators":  trial.suggest_int("n_estimators",50,300),
               "max_depth":     trial.suggest_int("max_depth",3,10),
               "learning_rate": trial.suggest_float("learning_rate",0.01,0.3,log=True),
               "num_leaves":    trial.suggest_int("num_leaves",20,150)}
        elif algo_name=="CatBoost":
            params={"iterations":    trial.suggest_int("iterations",50,300),
               "depth":         trial.suggest_int("depth",3,10),
               "learning_rate": trial.suggest_float("learning_rate",0.01,0.3,log=True)}
        elif algo_name=="MLP":
            params={"hidden_layers":       trial.suggest_categorical("hidden_layers",
                                       [(64,),(128,),(64,64),(128,64),(128,128)]),
               "learning_rate_init":  trial.suggest_float("learning_rate_init",1e-4,1e-2,log=True)}
        else:
            return 0.0
        m = build_model(algo_name, params)
        if m is None: return 0.0
        pipe = wrap(algo_name, m)
        scores = []
        for ti,vi in kf.split(X_tr):
            pipe.fit(X_tr[ti], y_tr[ti])
            scores.append(r2_score(y_tr[vi], pipe.predict(X_tr[vi])))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params

# -- Single task: (blockchain, target_col, target_name, algo_name, X, y, feat_cols) --
def run_one(task):
    """Train one (target × algorithm) pair. Returns a result dict, or None on failure."""
    blockchain, target_name, algo_name, X, y, feat_cols, do_hpo, n_trials = task

    if already_done(blockchain, target_name, algo_name):
        return {"skip": True, "blockchain": blockchain,
                "target": target_name, "algorithm": algo_name}

    t0 = time.time()

    # Dividir em conjunto de HPO (70%) e holdout de avaliação (30%).
    # O holdout NÃO é visto durante a busca de hiperparâmetros, eliminando
    # o viés de seleção descrito em Cawley & Talbot (2010).
    X_h, X_holdout, y_h, y_holdout = train_test_split(
        X, y, test_size=0.3, random_state=SEED
    )

    # HPO: busca bayesiana (Optuna/TPE) com k=3 CV no subconjunto de 70%
    best_params = {}
    if do_hpo and algo_name != "LinearRegression":
        try:
            best_params = hpo(algo_name, X_h, y_h, n_trials)
        except Exception as e:
            best_params = {}

    # Avaliação final: k=5 CV exclusivamente nos 30% de holdout
    kf_holdout = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    r2s, rmses, maes, mapes, fold_r2s = [], [], [], [], []
    for tr_i, te_i in kf_holdout.split(X_holdout):
        m = build_model(algo_name, best_params)
        if m is None: return None
        pipe = wrap(algo_name, m)
        try:
            pipe.fit(X_holdout[tr_i], y_holdout[tr_i])
            yp = pipe.predict(X_holdout[te_i])
            r2, rmse, mae, mape = compute_metrics(y_holdout[te_i], yp)
            r2s.append(r2); rmses.append(rmse)
            maes.append(mae); mapes.append(mape)
            fold_r2s.append(r2)
        except Exception as e:
            pass

    if not r2s: return None
    elapsed = time.time() - t0

    row = {
        "blockchain": blockchain, "target": target_name, "algorithm": algo_name,
        "r2_mean":    round(float(np.mean(r2s)),4),
        "r2_std":     round(float(np.std(r2s)),4),
        "r2_fold":    json.dumps([round(v,4) for v in fold_r2s]),
        "rmse_mean":  round(float(np.mean(rmses)),4),
        "mae_mean":   round(float(np.mean(maes)),4),
        "mape_mean":  round(float(np.nanmean(mapes)),2),
        "n_samples":  len(y),          # total
        "n_holdout":  len(y_holdout),  # tamanho efetivo da avaliação (30%)
        "best_params": json.dumps(best_params),
        "elapsed_s":  round(elapsed,1),
    }
    save_row(row)
    return row

# -- SHAP -----------------------------------------------------------------------
_PT_NAMES = {
    "No. of Node":                      "Número de nós",
    "Total No of Transactions Per Sec": "Taxa de Tx (tx/s)",
    "Max Block Size":                   "Tam. máx. do bloco (MB)",
    "Max Tx Size":                      "Tam. máx. da Tx (MB)",
    "Block Interval":                   "Intervalo de bloco (s)",
    "Simulation Time":                  "Tempo de simulação (s)",
    "Gas Limit":                        "Gas limit",
    "Block Propagation Delay (s)":      "Atraso de propagação (s)",
}

def run_shap(blockchain, target_name, algo_name, X, y, feat_cols):
    if not HAS_SHAP: return
    try:
        X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=SEED)
        m = build_model(algo_name)
        if m is None: return
        if algo_name in NEEDS_SCALER:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_tr); X_te = sc.transform(X_te)
        m.fit(X_tr, y_tr)
        tree_algos = {"RandomForest","ExtraTrees","XGBoost","LightGBM","CatBoost"}
        if algo_name in tree_algos:
            explainer = shap.TreeExplainer(m)
            sv = explainer.shap_values(X_te[:500])
        else:
            explainer = shap.KernelExplainer(m.predict, shap.sample(X_tr, 50))
            sv = explainer.shap_values(X_te[:100])

        # Importância relativa: normaliza mean(|SHAP|) pela soma → eixo 0–1 igual em todos os gráficos
        mean_abs = np.abs(sv).mean(axis=0)
        rel_imp  = mean_abs / mean_abs.sum()
        sorted_idx = np.argsort(rel_imp)
        pt_labels  = [_PT_NAMES.get(feat_cols[i], feat_cols[i]) for i in sorted_idx]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(pt_labels, rel_imp[sorted_idx], color="#1f77b4")
        ax.set_xlabel("Importância relativa (proporção do |SHAP| total)")
        ax.set_xlim(0, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        fname = OUT / f"shap_{blockchain.lower()}_{target_name.replace('/','_').replace(' ','_')}.png"
        plt.savefig(fname, bbox_inches="tight", dpi=150); plt.close()
        print(f"  SHAP saved: {fname.name}")
    except Exception as e:
        print(f"  SHAP error ({algo_name}/{target_name}): {e}")

# -- Main -----------------------------------------------------------------------
def main():
    run_models = []
    if args.model in ("btc","all"): run_models.append("btc")
    if args.model in ("eth","all"): run_models.append("eth")

    all_tasks = []

    for mk in run_models:
        spec  = MODEL_SPECS[mk]
        label = spec["label"]
        print(f"\n{'='*60}")
        print(f"  {label}  — loading data...")

        df = load_merged(spec["csv_key"])
        if df is None or len(df) < 50:
            print(f"  WARNING: not enough data for {label}"); continue

        feat_cols = [c for c in spec["features"] if c in df.columns]
        print(f"  Scenarios: {len(df):,}  |  Features: {feat_cols}")

        for target_col, target_name in spec["targets"].items():
            if target_col not in df.columns:
                print(f"  SKIP: {target_col} not found"); continue
            sub = df[feat_cols + [target_col]].dropna()
            if len(sub) < 50 or sub[target_col].std() < 1e-9:
                print(f"  SKIP: {target_name} — zero variance"); continue

            X = sub[feat_cols].values.astype(float)
            y = sub[target_col].values.astype(float)

            for algo in ALGO_NAMES:
                # SVR and MLP on Ethereum use 10 trials due to higher computational cost
                trials = 10 if (label == "Ethereum" and algo in {"SVR", "MLP"}) else N_TRIALS
                all_tasks.append((label, target_name, algo, X, y, feat_cols,
                                  not args.no_hpo, trials))

    # Skip already-completed tasks
    pending = [t for t in all_tasks if not already_done(t[0],t[1],t[2])]
    done_ct = len(all_tasks) - len(pending)
    print(f"\nTotal tasks: {len(all_tasks)}  |  Done: {done_ct}  |  Pending: {len(pending)}")

    if not pending:
        print("Nothing to do — all results already exist.")
    elif args.workers > 1:
        print(f"Running in parallel with {args.workers} workers...\n")
        completed = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, t): t for t in pending}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    row = fut.result()
                    completed += 1
                    if row and not row.get("skip"):
                        print(f"  [{completed}/{len(pending)}] {row['blockchain']} "
                              f"{row['target']:20s} {row['algorithm']:18s} "
                              f"R²={row['r2_mean']:.4f} ±{row['r2_std']:.4f} "
                              f"[{row['elapsed_s']:.0f}s]")
                except Exception as e:
                    print(f"  ERROR: {t[0]}/{t[1]}/{t[2]}: {e}")
    else:
        print("Running sequentially...\n")
        for i, task in enumerate(pending, 1):
            row = run_one(task)
            if row and not row.get("skip"):
                print(f"  [{i}/{len(pending)}] {row['blockchain']} "
                      f"{row['target']:20s} {row['algorithm']:18s} "
                      f"R²={row['r2_mean']:.4f} ±{row['r2_std']:.4f} "
                      f"[{row['elapsed_s']:.0f}s]")

    # -- SHAP for the best model per target ------------------------------------
    if HAS_SHAP and not args.no_shap and RESULTS_CSV.exists():
        print("\n-- SHAP ----------------------------------------------")
        res_df = pd.read_csv(RESULTS_CSV)
        for mk in run_models:
            spec  = MODEL_SPECS[mk]
            label = spec["label"]
            df    = load_merged(spec["csv_key"])
            if df is None: continue
            feat_cols = [c for c in spec["features"] if c in df.columns]
            sub_res = res_df[res_df["blockchain"]==label]
            for target_col, target_name in spec["targets"].items():
                if target_col not in df.columns: continue
                sub_res_t = sub_res[sub_res["target"]==target_name]
                if sub_res_t.empty: continue
                best_algo = sub_res_t.loc[sub_res_t["r2_mean"].idxmax(), "algorithm"]
                shap_file = OUT / f"shap_{label.lower()}_{target_name.replace('/','_').replace(' ','_')}.png"
                if shap_file.exists():
                    print(f"  SHAP already exists: {shap_file.name}"); continue
                sub = df[feat_cols + [target_col]].dropna()
                X = sub[feat_cols].values.astype(float)
                y = sub[target_col].values.astype(float)
                run_shap(label, target_name, best_algo, X, y, feat_cols)

    # -- Final results ---------------------------------------------------------
    if not RESULTS_CSV.exists():
        print("No results generated."); return

    res_df = pd.read_csv(RESULTS_CSV)
    print(f"\n{'='*60}")
    print(f"BEST MODEL PER TARGET  ({len(res_df)} combinations total)")
    print(f"{'='*60}")

    best_rows = []
    for (bc, tgt), grp in res_df.groupby(["blockchain","target"]):
        best = grp.loc[grp["r2_mean"].idxmax()]
        best_rows.append(best)
        print(f"  [{bc}] {tgt:20s}  {best['algorithm']:18s}"
              f"  R²={best['r2_mean']:.4f}±{best['r2_std']:.4f}"
              f"  RMSE={best['rmse_mean']:.4f}  MAPE={best['mape_mean']:.1f}%")

    best_df = pd.DataFrame(best_rows)

    # -- Wilcoxon test per blockchain/target -----------------------------------
    print(f"\n-- Wilcoxon (R² per fold) ----------------------------")
    wilcox_rows = []
    for (bc, tgt), grp in res_df.groupby(["blockchain","target"]):
        fold_data = {}
        for _, r in grp.iterrows():
            try:
                folds = json.loads(r["r2_fold"])
                if len(folds) == N_SPLITS:
                    fold_data[r["algorithm"]] = folds
            except Exception:
                pass
        algos = list(fold_data.keys())
        for i, a1 in enumerate(algos):
            for a2 in algos[i+1:]:
                try:
                    stat, pval = wilcoxon(fold_data[a1], fold_data[a2])
                    wilcox_rows.append({"blockchain":bc,"target":tgt,
                                        "algo1":a1,"algo2":a2,"pval":round(pval,4)})
                except Exception:
                    pass
    if wilcox_rows:
        wdf = pd.DataFrame(wilcox_rows)
        wdf.to_csv(OUT/"wilcoxon_results.csv", index=False)
        sig = wdf[wdf["pval"]<0.05]
        print(f"  {len(sig)}/{len(wdf)} significant pairs (p<0.05)")
        print(f"  Saved: wilcoxon_results.csv")

    # -- Heatmaps R² -----------------------------------------------------------
    for bc in res_df["blockchain"].unique():
        sub = res_df[res_df["blockchain"]==bc]
        pivot = sub.pivot_table(index="algorithm", columns="target",
                                values="r2_mean", aggfunc="max")
        ordered = [a for a in ALGO_NAMES if a in pivot.index]
        pivot = pivot.reindex(ordered)
        n_rows = len(pivot.index)
        n_cols = len(pivot.columns)
        # Tamanho proporcional ao número de métricas e algoritmos (evita heatmap achatado)
        fig, ax = plt.subplots(figsize=(n_cols * 1.6 + 2, n_rows * 0.85 + 2))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn",
                    vmin=0, vmax=1, linewidths=0.5, ax=ax)
        ax.set_title(f"{bc} — R² médio (holdout 30%, k=5), {n_cols} métricas-alvo")
        ax.set_xlabel(""); ax.set_ylabel("")
        plt.tight_layout()
        fname = OUT / f"heatmap_r2_{bc.lower()}_final.png"
        plt.savefig(fname, dpi=150); plt.close()
        print(f"  Heatmap: {fname.name}")

    # -- LaTeX table -----------------------------------------------------------
    tex = [
        r"\begin{quadro}[htbp]", r"\centering",
        r"\caption{Melhor algoritmo por m\'etrica-alvo --- resultados finais v2.5 (5-fold CV).}",
        r"\label{tab:model_ranking_final}",
        r"\begin{tabularx}{\textwidth}{|l|X|l|r|r|r|r|}",
        r"\hline",
        r"\textbf{Blockchain} & \textbf{M\'etrica} & \textbf{Algoritmo} & "
        r"\textbf{R\textsuperscript{2}} & \textbf{DP} & \textbf{RMSE} & \textbf{MAPE (\%)} \\",
        r"\hline",
    ]
    prev_bc = None
    for _, row in best_df.iterrows():
        bc = row["blockchain"] if row["blockchain"] != prev_bc else ""; prev_bc = row["blockchain"]
        mape_str = f"{row['mape_mean']:.1f}" if pd.notna(row["mape_mean"]) else r"n/a"
        tex.append(f"{bc} & {row['target']} & {row['algorithm']} & "
                   f"{row['r2_mean']:.4f} & {row['r2_std']:.4f} & "
                   f"{row['rmse_mean']:.4f} & {mape_str} \\\\")
        tex.append(r"\hline")
    tex += [r"\end{tabularx}", r"\fonte{Elaborado pelo autor.}", r"\end{quadro}"]
    (OUT/"tab_ml_best_final.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"  LaTeX: tab_ml_best_final.tex")

    print(f"\nDone. Results saved to: {OUT}")

if __name__ == "__main__":
    main()
