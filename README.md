# Blockchain Performance Prediction with Machine Learning

Simulation and ML pipeline for the Master's dissertation:

> **Rodrigues, W. M.; Rissino, S. D.; Komati, K. S.**
> *Predição de Métricas de Desempenho de Redes Blockchain com Aprendizado de Máquina.*
> MSc Dissertation — PPComp, IFES, 2026.

Associated publication: [CILAMCE-2024](https://publicacoes.softaliza.com.br/cilamce/article/view/8215)

---

## What this repo contains

1. **Simulation scripts** — 36,915 scenarios generated with BlockSim (5,040 Bitcoin + 31,875 Ethereum)
2. **Ethereum bug fixes** — two critical errors corrected in the original BlockSim model
3. **ML pipeline** — 11 algorithms, Optuna/TPE HPO (50 trials), 5-fold CV, SHAP analysis

## Key results

| Protocol | Best model | Metric | R² |
|----------|-----------|--------|----|
| Bitcoin | ExtraTrees | Tx/Block | 1.0000 |
| Bitcoin | LightGBM | Throughput | 0.9716 |
| Ethereum | ExtraTrees | Total Blocks | 0.9996 |
| Ethereum | LightGBM | Throughput | 0.9962 |
| Ethereum | CatBoost | Uncle Rate | 0.9789 |

> Bitcoin Stale Rate: R²=0.107 — structural issue (76% zeros), not a model limitation.

---

## Quickstart

```bash
git clone https://github.com/WillianMR/blockchain-performance-ml.git
cd blockchain-performance-ml
pip install -r requirements.txt

# Step 1 — generate simulation data
python run_blocksim_batch_v2.py --model 1 --workers 5 --worker 0  # Bitcoin
python run_blocksim_batch_v2.py --model 2 --workers 5 --worker 0  # Ethereum
python run_blocksim_batch_v2.py --model 1 --merge

# Step 2 — run ML pipeline
python run_pipeline_final.py --model all --workers 4

# Results: output_v2/analysis/pipeline_final/
#   ml_results_final.csv   — R², RMSE, MAE, MAPE per model × metric × protocol
#   shap_*.png             — SHAP importance plots
```

> The simulation scripts resume automatically from interruptions.

---

## Ethereum Bug Fixes

Two critical bugs in the original [BlockSim](https://github.com/maher243/BlockSim) Ethereum model were identified and corrected.

**Bug 1 — `Models/Ethereum/Consensus.py`: block interval ignored**

```python
# Before (broken): ignores p.Binterval entirely
return random.expovariate(hashPower)

# After (fixed): mean inter-block time = Binterval / miner_share
return random.expovariate(miner_share / p.Binterval)
```

Without this fix, a simulation with `simtime=5000s` and `blk_interval=60s` produced ~5,000 blocks instead of ~83.

**Bug 2 — `Models/Ethereum/BlockCommit.py`: instantaneous block propagation**

```python
# Before (broken): changed API caused silent zero-delay propagation
blockDelay = Network.block_prop_delay()

# After (fixed): sample from Exponential(mean=p.Bdelay)
block_delay = random.expovariate(1 / p.Bdelay)
```

Without this fix, all scenarios ran with zero propagation delay regardless of the configured `p.Bdelay`, invalidating uncle rate and stale rate metrics.

---

## Credits

Built on top of [BlockSim](https://github.com/maher243/BlockSim) by Alharby & van Moorsel (2020) and its [Bitcoin SegWit extension](https://github.com/Unipisa/BlockSim) by Basile et al. (2022).

## License

Apache 2.0 — see [LICENSE](LICENSE).
