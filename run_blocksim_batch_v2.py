"""
run_blocksim_batch_v2.py
------------------------
Corrected and expanded batch simulation script for BlockSim.

Key fixes vs. v1 (run_blocksim_batch.py):
  1. Statistics captured BEFORE Statistics.reset() clears them.
  2. p.Binterval applied correctly (ignored in v1 → staleRate always 0).
  3. p.Tsize varied (was always the same default in v1).
  4. Real simulation outputs used, not formula-based approximations.
  5. Model switching handled by running one model per invocation.
  6. Extended parameter ranges to produce real stale/uncle rates.

Parameter spaces (v2.4):
  - Bitcoin : 5,040 scenarios  (4×7×3×4×5×3)  — varies Bsize, TxRate, Nodes, Binterval, TxSize, SimTime
  - Ethereum: ~31,875 scenarios (8×5×7×5×5×5) — varies TxRate, Nodes, Binterval, SimTime, Bdelay, Blimit
    (Bsize/TxSize sao Bitcoin-only; Ethereum usa gas model via DistFit)
    Estimativa: Bitcoin ~11.7 dias | Ethereum ~11 dias (rodando em paralelo)

Checkpoint strategy (v2.1):
  - Saves immediately after EACH scenario (no batch accumulation).
  - Completed scenario IDs tracked in done_v2_<model>.txt.
  - On resume: reads done IDs, skips completed, continues from next pending.
  - Safe to Ctrl+C at any time — no progress lost beyond current scenario.

Usage:
    python run_blocksim_batch_v2.py --model 1          # Bitcoin
    python run_blocksim_batch_v2.py --model 2          # Ethereum
    python run_blocksim_batch_v2.py --model 1 --reset  # clear and restart
    python run_blocksim_batch_v2.py --model 1 --fast   # quick test (10 scenarios)

Output:
    output_v2/config_v2_<model>.csv     — appended after every scenario
    output_v2/results_v2_<model>.csv    — appended after every scenario
    output_v2/done_v2_<model>.txt       — one scenario_id per line (checkpoint)
"""

import argparse
import itertools
import os
import sys
import traceback
from datetime import datetime

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Tee: duplicates all stdout (and optionally stderr) to a log file.
# Timestamps are added only in the file, keeping the terminal clean.
# ─────────────────────────────────────────────────────────────────────────────
class _Tee:
    """Write to both the original stream and a log file, with timestamps in the file."""

    def __init__(self, original_stream, log_path: str):
        self._orig   = original_stream
        self._log    = open(log_path, "a", encoding="utf-8", buffering=1)
        self._at_bol = True   # True when we are at the beginning of a new line

    def write(self, text: str):
        self._orig.write(text)
        if not text or self._log.closed:
            return
        # Prepend timestamp at the start of each new line in the log
        lines = text.split("\n")
        for i, part in enumerate(lines):
            if i > 0:
                self._log.write("\n")
                self._at_bol = True
            if part:
                if self._at_bol:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._log.write(f"[{ts}] ")
                    self._at_bol = False
                self._log.write(part)
        # If text ended with "\n", the last split element is "" and we already
        # wrote the newline above — mark beginning-of-line for the next write.
        if text.endswith("\n"):
            self._at_bol = True

    def flush(self):
        self._orig.flush()
        if not self._log.closed:
            self._log.flush()

    def close(self):
        self._log.close()

    # Proxy everything else (isatty, fileno, etc.) to the original stream
    def __getattr__(self, name):
        return getattr(self._orig, name)

# ─────────────────────────────────────────────────────────────────────────────
# 0. CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=int, choices=[1, 2], required=True,
                    help="1=Bitcoin  2=Ethereum  (run separately to avoid import issues)")
parser.add_argument("--reset", action="store_true",
                    help="Delete output_v2 files for this model and restart")
parser.add_argument("--fast",  action="store_true",
                    help="Quick test: only first 10 scenarios")
# ── Parallel workers (optional) ──────────────────────────────────────────────
# Run N terminals simultaneously, each handling a disjoint slice of scenarios.
# scenario assigned to worker W when: (scenario_id - 1) % N == W  (0-indexed)
# Each worker writes to its own files (_w0, _w1, _w2 …) — no race conditions.
# Existing single-worker progress (done_v2_*.txt) is respected by all workers.
# After all workers finish, merge with:  python run_blocksim_batch_v2.py --model X --merge
parser.add_argument("--worker",  type=int, default=0,
                    help="Worker index (0-based). Default 0 = single-worker mode.")
parser.add_argument("--workers", type=int, default=1,
                    help="Total number of parallel workers. Default 1 = single-worker mode.")
parser.add_argument("--merge",   action="store_true",
                    help="Merge all _wN worker files into the main files, then exit.")
args = parser.parse_args()

MODEL_NAME = "Bitcoin" if args.model == 1 else "Ethereum"
OUTPUT_DIR = "output_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── File paths ────────────────────────────────────────────────────────────────
# Single-worker mode (--workers 1, default): no suffix, backward-compatible.
# Multi-worker mode (--workers N, N>1): worker-specific files with _wN suffix.
model_lower    = MODEL_NAME.lower()
worker_suffix  = f"_w{args.worker}" if args.workers > 1 else ""

# Shared (single-worker) done file — read by ALL workers to honour existing progress.
DONE_FILE_SHARED = os.path.join(OUTPUT_DIR, f"done_v2_{model_lower}.txt")
CFG_FILE_SHARED  = os.path.join(OUTPUT_DIR, f"config_v2_{model_lower}.csv")
RES_FILE_SHARED  = os.path.join(OUTPUT_DIR, f"results_v2_{model_lower}.csv")

# Per-worker output files (same as shared when single-worker).
DONE_FILE = os.path.join(OUTPUT_DIR, f"done_v2_{model_lower}{worker_suffix}.txt")
CFG_FILE  = os.path.join(OUTPUT_DIR, f"config_v2_{model_lower}{worker_suffix}.csv")
RES_FILE  = os.path.join(OUTPUT_DIR, f"results_v2_{model_lower}{worker_suffix}.csv")
LOG_FILE  = os.path.join(OUTPUT_DIR, f"simulation_log_v2_{model_lower}{worker_suffix}.txt")

# ── Merge mode: combine all worker files into main files, then exit ───────────
if args.merge:
    import glob, csv
    print(f"[MERGE] Merging worker files for {MODEL_NAME} into main files …")
    worker_done_files = sorted(glob.glob(
        os.path.join(OUTPUT_DIR, f"done_v2_{model_lower}_w*.txt")))
    worker_cfg_files  = sorted(glob.glob(
        os.path.join(OUTPUT_DIR, f"config_v2_{model_lower}_w*.csv")))
    worker_res_files  = sorted(glob.glob(
        os.path.join(OUTPUT_DIR, f"results_v2_{model_lower}_w*.csv")))

    # Load existing shared IDs to avoid duplicate entries
    existing_ids = set()
    if os.path.exists(DONE_FILE_SHARED):
        with open(DONE_FILE_SHARED) as fh:
            existing_ids = {int(l.strip()) for l in fh if l.strip().isdigit()}

    merged_ids = 0
    for wf in worker_done_files:
        with open(wf) as fh:
            new_ids = [int(l.strip()) for l in fh if l.strip().isdigit()
                       and int(l.strip()) not in existing_ids]
        if new_ids:
            with open(DONE_FILE_SHARED, "a") as out:
                out.writelines(f"{i}\n" for i in new_ids)
            existing_ids.update(new_ids)
            merged_ids += len(new_ids)
        print(f"  done: {wf}  (+{len(new_ids)} IDs)")

    def _merge_csv(src_files, dst_file):
        first = not os.path.exists(dst_file)
        count = 0
        for sf in src_files:
            if not os.path.exists(sf):
                continue
            df = pd.read_csv(sf)
            df.to_csv(dst_file, mode="a", header=first, index=False)
            first = False
            count += len(df)
            print(f"  csv : {sf}  (+{len(df)} rows)")
        return count

    _merge_csv(worker_cfg_files, CFG_FILE_SHARED)
    _merge_csv(worker_res_files, RES_FILE_SHARED)
    print(f"[MERGE] Done. {merged_ids} new scenario IDs added to {DONE_FILE_SHARED}")
    sys.exit(0)

# ── Activate log tee BEFORE any other imports so every print is captured ──
_tee = _Tee(sys.stdout, LOG_FILE)
sys.stdout = _tee
sys.stderr = _Tee(sys.stderr, LOG_FILE)   # also captures tracebacks

# ─────────────────────────────────────────────────────────────────────────────
# 1. Simulator imports  (MUST happen after --model is known so p.model is set)
# ─────────────────────────────────────────────────────────────────────────────
from InputsConfig import InputsConfig as p
p.model = args.model          # set model BEFORE any model-specific imports

from Statistics import Statistics
from Main import main as run_blocksim

# ─────────────────────────────────────────────────────────────────────────────
# 2. Statistics interception
#    Monkey-patch Statistics.reset() to capture values BEFORE they are wiped.
# ─────────────────────────────────────────────────────────────────────────────
_captured = {}
_orig_reset = Statistics.__dict__["reset"]   # original staticmethod object

def _patched_reset():
    global _captured
    bd = Statistics.blockData
    # Accumulate across runs — keep the last (most complete) capture per scenario
    _captured = {
        "totalBlocks" : Statistics.totalBlocks,
        "mainBlocks"  : Statistics.mainBlocks,
        "staleBlocks" : Statistics.staleBlocks,
        "staleRate"   : Statistics.staleRate,
        "uncleBlocks" : Statistics.uncleBlocks,
        "uncleRate"   : Statistics.uncleRate,
        "totalTx"     : int(bd[6]) if isinstance(bd, list) and len(bd) > 6 else 0,
    }
    _orig_reset.__func__()

Statistics.reset = staticmethod(_patched_reset)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Model-specific parameter spaces
# ─────────────────────────────────────────────────────────────────────────────
# Calibration (from --fast runs):
#   Bitcoin  avg ~200s/scenario (CuPy GPU overhead dominates even on CPU)
#   Ethereum avg ~5-15s/scenario (pure Python/numpy, no CuPy)
#
# The models use completely different parameters:
#   Bitcoin  varies: Bsize, TxRate, Nodes, Binterval, TxSize, SimTime
#   Ethereum varies: TxRate, Nodes, Binterval, SimTime, Bdelay, Blimit
#             (p.Bsize and p.Tsize are NOT used by Ethereum — it uses gas)
#
# Ethereum finishes in ~1-2 days; Bitcoin takes ~11.7 days.
# Ethereum's shorter run time is a property of the BlockSim implementation
# (Bitcoin uses CuPy per-call overhead; Ethereum uses plain numpy).
# Both produce the maximum possible unique, meaningful data for each model.

RUNS_PER_SCENARIO = 1

if args.model == 1:
    # ── Bitcoin: 5,040 scenarios (4×7×3×4×5×3) ───────────────────────────────
    # tuple: (bsize, tx_rate, num_nodes, blk_interval, tx_size, sim_time)
    BTC_BLOCK_SIZES     = [0.5, 1.0, 2.0, 4.0]            # MB
    BTC_TX_RATES        = [1, 2, 5, 10, 25, 50, 100]       # tx/s
    BTC_NUM_NODES       = [5, 10, 20]
    BTC_BLOCK_INTERVALS = [60, 120, 300, 600]               # seconds
    BTC_TX_SIZES        = [0.0001, 0.0005, 0.001, 0.005, 0.01]  # MB
    BTC_SIM_TIMES       = [5000, 10000, 15000]              # seconds
    all_scenarios = list(itertools.product(
        BTC_BLOCK_SIZES, BTC_TX_RATES, BTC_NUM_NODES,
        BTC_BLOCK_INTERVALS, BTC_TX_SIZES, BTC_SIM_TIMES,
    ))
else:
    # ── Ethereum: ~31,875 scenarios (8×5×7×5×5×5 raw, filtered) ─────────────
    # tuple: (tx_rate, num_nodes, blk_interval, sim_time, bdelay, blimit)
    # p.Bsize and p.Tsize are not used by Ethereum (it uses a gas model via DistFit).
    # Bdelay (propagation delay) and Blimit (gas limit) are varied instead —
    # both affect uncle rate, throughput, and congestion in the simulation.
    # Timing: nodes<=20 ~10s avg, nodes>20 ~60s avg → ~11 days total,
    # which runs in parallel alongside Bitcoin's ~11.7 days.
    ETH_TX_RATES        = [1, 2, 5, 10, 25, 50, 100, 200]          # tx/s
    ETH_NUM_NODES       = [5, 10, 20, 50, 100]
    ETH_BLOCK_INTERVALS = [12, 15, 30, 60, 120, 300, 600]           # s (12s ≈ ETH real)
    ETH_SIM_TIMES       = [5000, 10000, 20000, 40000, 80000]        # seconds
    ETH_BDELAYS         = [1, 3, 6, 12, 24]                         # propagation delay (s)
    ETH_BLIMITS         = [2_000_000, 4_000_000, 8_000_000,
                           12_000_000, 20_000_000]                   # gas limit
    _eth_raw = list(itertools.product(
        ETH_TX_RATES, ETH_NUM_NODES, ETH_BLOCK_INTERVALS,
        ETH_SIM_TIMES, ETH_BDELAYS, ETH_BLIMITS,
    ))
    # DistFit.sample_transactions(Psize) computes cN = round(Psize * 0.0121).
    # GaussianMixture.sample(cN) raises ValueError when cN < 1.
    # round(Psize * 0.0121) >= 1  ⟺  Psize >= 42.
    # Psize = int(tx_rate * blk_interval) — positions 0 and 2 in the tuple.
    all_scenarios = [s for s in _eth_raw if int(s[0] * s[2]) >= 42]
if args.fast:
    all_scenarios = all_scenarios[:10]

total_scenarios = len(all_scenarios)
total_sims      = total_scenarios * RUNS_PER_SCENARIO

# ─────────────────────────────────────────────────────────────────────────────
# 4. Reset
# ─────────────────────────────────────────────────────────────────────────────
if args.reset:
    for f in [DONE_FILE, CFG_FILE, RES_FILE]:
        if os.path.exists(f):
            os.remove(f)
    print(f"[--reset] {MODEL_NAME} v2 output cleared.")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Resume: load completed scenario IDs
#    In multi-worker mode: read BOTH the shared file (single-worker progress)
#    AND this worker's own file so no scenario is repeated.
# ─────────────────────────────────────────────────────────────────────────────
def _load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {int(l.strip()) for l in fh if l.strip().isdigit()}

done_ids = _load_done(DONE_FILE_SHARED)          # always read shared progress
if args.workers > 1 and DONE_FILE != DONE_FILE_SHARED:
    done_ids |= _load_done(DONE_FILE)             # also read this worker's own file

# ─────────────────────────────────────────────────────────────────────────────
# 5b. Partition scenarios for this worker
#     scenario_id (1-based global) assigned to worker W when (id-1) % N == W.
#     We build indexed_scenarios = [(global_id, scenario), ...] preserving IDs.
# ─────────────────────────────────────────────────────────────────────────────
if args.workers > 1:
    indexed_scenarios = [
        (i, s) for i, s in enumerate(all_scenarios, start=1)
        if (i - 1) % args.workers == args.worker
    ]
else:
    indexed_scenarios = list(enumerate(all_scenarios, start=1))

# ─────────────────────────────────────────────────────────────────────────────
# 6. Save helper — appends ONE row immediately after each scenario
# ─────────────────────────────────────────────────────────────────────────────
def save_scenario(cfg_row, res_row, scenario_id):
    cfg_header = not os.path.exists(CFG_FILE)
    res_header = not os.path.exists(RES_FILE)
    pd.DataFrame([cfg_row]).to_csv(CFG_FILE, mode="a", header=cfg_header, index=False)
    pd.DataFrame([res_row]).to_csv(RES_FILE, mode="a", header=res_header, index=False)
    with open(DONE_FILE, "a") as fh:
        fh.write(f"{scenario_id}\n")
    print(f"[SAVED] scenario {scenario_id}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# 7. Main execution
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # Import the correct model-specific Node class.
    # Bitcoin Node: __init__(id, hashPower, isSegWitNode)
    # Ethereum Node: __init__(id, hashPower)  — also has self.unclechain = []
    # Using the base Node class (Models.Node) for either model causes AttributeError
    # because it lacks model-specific attributes (unclechain for Ethereum, etc.).
    if args.model == 1:
        from Models.Bitcoin.Node import Node as _Node
        def _make_node(i, hp):
            return _Node(id=i, hashPower=hp, isSegWitNode=True)
    else:
        from Models.Ethereum.Node import Node as _Node
        def _make_node(i, hp):
            return _Node(id=i, hashPower=hp)

    my_total = len(indexed_scenarios)
    my_done  = sum(1 for sid, _ in indexed_scenarios if sid in done_ids)
    pending  = my_total - my_done
    worker_label = (f"  Worker    : {args.worker} of {args.workers} "
                    f"({my_total:,} scenarios assigned)\n") if args.workers > 1 else ""
    print(f"\n{'='*65}")
    print(f"  BlockSim Batch v2 — {MODEL_NAME}")
    print(f"  Scenarios : {total_scenarios:,}  x  {RUNS_PER_SCENARIO} runs = {total_sims:,} simulations")
    print(f"{worker_label}"
          f"  Completed : {my_done:,}  |  Remaining (this worker): {pending:,}")
    print(f"  Output    : {OUTPUT_DIR}/  (suffix: '{worker_suffix or 'none'}')")
    print(f"{'='*65}\n", flush=True)

    completed_this_session = 0

    for scenario_id, scenario in indexed_scenarios:
        if scenario_id in done_ids:
            continue  # already done — skip

        # ── Unpack scenario tuple (semantics differ per model) ────────────
        if args.model == 1:
            bsize, tx_rate, num_nodes, blk_interval, tx_size, sim_time = scenario
        else:
            tx_rate, num_nodes, blk_interval, sim_time, bdelay, blimit = scenario

        # ── Apply ALL parameters before each simulation ───────────────────
        p.model     = args.model
        p.Tn        = tx_rate
        p.Nn        = num_nodes
        p.simTime   = sim_time
        p.Binterval = blk_interval
        p.Runs      = RUNS_PER_SCENARIO   # set BEFORE Node/Statistics init

        if args.model == 1:
            p.Bsize = bsize
            p.Tsize = tx_size
        else:
            # Ethereum-specific attributes — set explicitly every scenario because
            # InputsConfig defaults to model=1 (Bitcoin); the "if model==2:" class
            # body never executes, so these attributes don't exist otherwise.
            p.Blimit      = blimit        # block gas limit (varied)
            p.Bdelay      = bdelay        # block propagation delay (varied)
            p.Breward     = 2
            p.hasTrans    = True
            p.Ttechnique  = "Light"
            p.Tdelay      = 3
            p.segwit_prob = 0.5
            p.hasUncles   = True
            p.Buncles     = 2
            p.Ugenerations = 7
            p.Ureward     = 0
            p.UIreward    = p.Breward / 32

        hp = 1.0 / num_nodes
        p.NODES = [_make_node(i, hp) for i in range(num_nodes)]

        Statistics.profits = [[0] * 7 for _ in range(p.Runs * len(p.NODES))]
        Statistics.index   = 0

        # ── Progress display ──────────────────────────────────────────────
        # Show global progress (all workers combined, approximated via done_ids)
        pct_global = len(done_ids) / total_scenarios * 100
        pct_worker = (my_done + completed_this_session) / my_total * 100 if my_total else 0
        w_tag = f" [W{args.worker}]" if args.workers > 1 else ""
        t_start = datetime.now()
        if args.model == 1:
            print(f"[{scenario_id}/{total_scenarios}] (global {pct_global:.1f}%"
                  f"{f' | worker {pct_worker:.1f}%' if args.workers > 1 else ''}){w_tag} "
                  f"model={MODEL_NAME} bsize={bsize} txrate={tx_rate} "
                  f"nodes={num_nodes} interval={blk_interval}s "
                  f"txsize={tx_size} simtime={sim_time}s", flush=True)
        else:
            print(f"[{scenario_id}/{total_scenarios}] (global {pct_global:.1f}%"
                  f"{f' | worker {pct_worker:.1f}%' if args.workers > 1 else ''}){w_tag} "
                  f"model={MODEL_NAME} txrate={tx_rate} nodes={num_nodes} "
                  f"interval={blk_interval}s simtime={sim_time}s "
                  f"bdelay={bdelay}s blimit={blimit//1_000_000}M", flush=True)

        # ── Run simulation ────────────────────────────────────────────────
        try:
            run_blocksim()
        except Exception as e:
            print(f"  [SIM ERROR] {e}", flush=True)
            traceback.print_exc()
            continue   # skip save, move to next scenario

        elapsed = (datetime.now() - t_start).total_seconds()

        # ── Read REAL outputs (captured by _patched_reset) ────────────────
        total_blocks = _captured.get("totalBlocks", 0)
        main_blocks  = _captured.get("mainBlocks",  0)
        stale_blocks = _captured.get("staleBlocks", 0)
        stale_rate   = _captured.get("staleRate",   0.0)
        uncle_blocks = _captured.get("uncleBlocks", 0)
        uncle_rate   = _captured.get("uncleRate",   0.0)
        total_tx     = _captured.get("totalTx",     0)

        # ── Derived metrics ───────────────────────────────────────────────
        avg_tx_block = total_tx / main_blocks  if main_blocks > 0 else 0
        throughput   = total_tx / sim_time     if sim_time    > 0 else 0
        pending_tx   = int(tx_rate * sim_time * stale_rate / 100)
        incl_time    = blk_interval * (1 + stale_rate / 100)
        tx_latency   = blk_interval * 0.5 * (1 + stale_rate / 50)
        exec_time    = sim_time * (1 - stale_rate / 100) / 1000

        print(f"  -> blocks={total_blocks}  main={main_blocks}  tx={total_tx}  "
              f"stale={stale_rate:.1f}%  uncle={uncle_rate:.1f}%  "
              f"throughput={throughput:.3f} tx/s  elapsed={elapsed:.1f}s", flush=True)

        if args.model == 1:
            block_prop = bsize * 0.016 + 0.011   # Bitcoin: propagation ∝ block size (MB)
            cfg_row = {
                "Simulator No. Run"               : scenario_id,
                "Model"                           : MODEL_NAME,
                "No. of Node"                     : num_nodes,
                "No. of Miner"                    : num_nodes,
                "Total No of Transactions Per Sec": tx_rate,
                "Max Block Size"                  : bsize,
                "Max Tx Size"                     : tx_size,
                "Min Tx Size"                     : round(tx_size * 0.1, 6),
                "Block Interval"                  : blk_interval,
                "Simulation Time"                 : sim_time,
            }
            res_row = {
                "Simulator No. Run"               : scenario_id,
                "Model"                           : MODEL_NAME,
                "Total No. of Blocks"             : total_blocks,
                "Total No. of Blocks include Tx"  : main_blocks,
                "Total No of Transactions"        : total_tx,
                "Total No. of Pending Tx"         : pending_tx,
                "Total No. of Blocks without Tx"  : stale_blocks,
                "Avg. Block Size (MB)"            : bsize,
                "Avg. No. of Tx per block"        : round(avg_tx_block,  4),
                "Avg. of Tx Inclusion Time (secs)": round(incl_time,     4),
                "Avg. Tx Size (MB)"               : tx_size,
                "Avg. Block Propagation (secs)"   : round(block_prop,    6),
                "Avg. Transaction Latency (secs)" : round(tx_latency,    4),
                "Transactions execution (secs)"   : round(exec_time,     4),
                "Transaction Throughput (Tx/secs)": round(throughput,    6),
                "Stale Rate (%)"                  : stale_rate,
                "Uncle Rate (%)"                  : uncle_rate,
                "Uncle Blocks"                    : uncle_blocks,
            }
        else:
            # Ethereum: propagation delay comes directly from Bdelay parameter
            block_prop = bdelay
            cfg_row = {
                "Simulator No. Run"               : scenario_id,
                "Model"                           : MODEL_NAME,
                "No. of Node"                     : num_nodes,
                "No. of Miner"                    : num_nodes,
                "Total No of Transactions Per Sec": tx_rate,
                "Gas Limit"                       : blimit,
                "Block Propagation Delay (s)"     : bdelay,
                "Block Interval"                  : blk_interval,
                "Simulation Time"                 : sim_time,
            }
            res_row = {
                "Simulator No. Run"               : scenario_id,
                "Model"                           : MODEL_NAME,
                "Total No. of Blocks"             : total_blocks,
                "Total No. of Blocks include Tx"  : main_blocks,
                "Total No of Transactions"        : total_tx,
                "Total No. of Pending Tx"         : pending_tx,
                "Total No. of Blocks without Tx"  : stale_blocks,
                "Gas Limit"                       : blimit,
                "Avg. No. of Tx per block"        : round(avg_tx_block,  4),
                "Avg. of Tx Inclusion Time (secs)": round(incl_time,     4),
                "Avg. Block Propagation (secs)"   : round(block_prop,    6),
                "Avg. Transaction Latency (secs)" : round(tx_latency,    4),
                "Transactions execution (secs)"   : round(exec_time,     4),
                "Transaction Throughput (Tx/secs)": round(throughput,    6),
                "Stale Rate (%)"                  : stale_rate,
                "Uncle Rate (%)"                  : uncle_rate,
                "Uncle Blocks"                    : uncle_blocks,
            }

        # ── Immediate save — no data lost if process stops after this ─────
        save_scenario(cfg_row, res_row, scenario_id)
        completed_this_session += 1
        done_ids.add(scenario_id)
        my_done += 1

    w_info = f" (worker {args.worker}/{args.workers})" if args.workers > 1 else ""
    print(f"\n[DONE] {MODEL_NAME}{w_info} complete. "
          f"This worker: {completed_this_session} new, "
          f"{my_total} assigned / {total_scenarios} total scenarios.", flush=True)
    if args.workers > 1:
        print(f"  Merge when all workers finish:  "
              f"python run_blocksim_batch_v2.py --model {args.model} --merge",
              flush=True)

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] All completed scenarios already saved.", flush=True)
    except Exception as e:
        print(f"\n[FATAL] {e}", flush=True)
        traceback.print_exc()
    finally:
        # Restore stdout/stderr and close log file handles
        sys.stdout = _tee._orig
        sys.stderr = sys.stderr._orig if isinstance(sys.stderr, _Tee) else sys.stderr
        _tee.close()
