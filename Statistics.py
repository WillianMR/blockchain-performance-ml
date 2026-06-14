# [OK] Statistics.py GPU-Optimized with CuPy

import cupy as cp
import pandas as pd
from InputsConfig import InputsConfig as p
from Models.Consensus import Consensus as c
from Models.Incentives import Incentives

class Statistics:

    totalBlocks = 0
    mainBlocks = 0
    totalUncles = 0
    uncleBlocks = 0
    staleBlocks = 0
    uncleRate = 0
    staleRate = 0
    blockData = []
    blocksResults = []
    profits = [[0 for _ in range(7)] for _ in range(p.Runs * len(p.NODES))]
    index = 0
    chain = []

    @staticmethod
    def calculate():
        Statistics.global_chain()
        Statistics.blocks_results()
        Statistics.profit_results()

    @staticmethod
    def blocks_results():
        trans = sum([len(b.transactions) for b in c.global_chain])
        Statistics.mainBlocks = len(c.global_chain) - 1
        Statistics.staleBlocks = Statistics.totalBlocks - Statistics.mainBlocks

        if Statistics.totalBlocks > 0:
            Statistics.staleRate = float(cp.round((Statistics.staleBlocks / Statistics.totalBlocks) * 100, 2).get())
        else:
            Statistics.staleRate = 0

        if p.model == 2:
            Statistics.uncleBlocks = sum([len(getattr(b, "uncles", [])) for b in c.global_chain])
            if Statistics.totalBlocks > 0:
                Statistics.uncleRate = float(cp.round((Statistics.uncleBlocks / Statistics.totalBlocks) * 100, 2).get())
            else:
                Statistics.uncleRate = 0
        else:
            Statistics.uncleRate = 0
            Statistics.uncleBlocks = 0

        Statistics.blockData = [
            Statistics.totalBlocks,
            Statistics.mainBlocks,
            Statistics.uncleBlocks,
            Statistics.uncleRate,
            Statistics.staleBlocks,
            Statistics.staleRate,
            trans
        ]
        Statistics.blocksResults.append(Statistics.blockData)


    @staticmethod
    def profit_results():
        miner_ids = cp.array([m.id for m in p.NODES])
        hash_powers = cp.array([m.hashPower if p.model != 0 else 0 for m in p.NODES])
        mined_blocks = cp.array([m.blocks for m in p.NODES])
        balances = cp.array([m.balance for m in p.NODES])
        uncles = cp.array([getattr(m, 'uncles', 0) if p.model == 2 else 0 for m in p.NODES])

        # Substituição de errstate com checagem de zero para evitar divisões inválidas
        if Statistics.mainBlocks > 0:
            main_block_percent = cp.round(mined_blocks / Statistics.mainBlocks * 100, 2)
        else:
            main_block_percent = cp.zeros_like(mined_blocks, dtype=cp.float32)

        if p.model == 2 and (Statistics.mainBlocks + Statistics.totalUncles) > 0:
            uncle_percent = cp.round((mined_blocks + uncles) / (Statistics.mainBlocks + Statistics.totalUncles) * 100, 2)
        else:
            uncle_percent = cp.zeros_like(mined_blocks, dtype=cp.float32)

        # Preenche a matriz de resultados
        for idx, miner in enumerate(p.NODES):
            i = Statistics.index + miner.id * p.Runs
            Statistics.profits[i][0] = miner.id
            Statistics.profits[i][1] = "NA" if p.model == 0 else miner.hashPower
            Statistics.profits[i][2] = miner.blocks
            Statistics.profits[i][3] = main_block_percent[idx].item()
            Statistics.profits[i][4] = uncles[idx].item()
            Statistics.profits[i][5] = uncle_percent[idx].item()
            Statistics.profits[i][6] = miner.balance

        Statistics.index += 1


    @staticmethod
    def global_chain():
        Statistics.chain = []  # limpa a chain atual para evitar acúmulo entre execuções

        for i in c.global_chain:
            if p.model in (0, 1):  # Bitcoin
                total_block_reward = p.Breward + Incentives.transactions_fee(i)
                block = [
                    i.depth, i.id, i.previous, i.timestamp, i.miner,
                    len(i.transactions), i.size, total_block_reward, i.weight
                ]
            elif p.model == 2:  # Ethereum
                usedgas = getattr(i, "usedgas", 0)
                uncles = getattr(i, "uncles", [])
                block = [
                    i.depth, i.id, i.previous, i.timestamp, i.miner,
                    len(i.transactions), usedgas, len(uncles)
                ]
            else:
                raise ValueError(f"[ERRO] Modelo desconhecido: {p.model}")

            Statistics.chain.append(block)


    @staticmethod
    def print_to_excel(fname):
        df1 = pd.DataFrame({'Block Time': [p.Binterval], 'No. Miners': [len(p.NODES)], 'Simulation Time': [p.simTime]})
        df2 = pd.DataFrame(Statistics.blocksResults)
        df2.columns = ['Total Blocks', 'Main Blocks', 'Uncle blocks', 'Uncle Rate', 'Stale Blocks', 'Stale Rate', '# transactions']

        df3 = pd.DataFrame(Statistics.profits)
        df3.columns = ['Miner ID', '% Hash Power', '# Mined Blocks', '% of main blocks', '# Uncle Blocks', '% of uncles', 'Profit']

        df4 = pd.DataFrame(Statistics.chain)
        if p.model == 2:
            if df4.shape[1] == 8:
                df4.columns = ['Block Depth', 'Block ID', 'Previous Block', 'Block Timestamp', 'Miner ID', '# transactions', 'Block Limit', 'Uncle Blocks']
            else:
                raise ValueError(f"[ERRO] Esperado 8 colunas para Ethereum, mas df4 tem {df4.shape[1]}")
        else:
            if df4.shape[1] == 9:
                df4.columns = ['Block Depth', 'Block ID', 'Previous Block', 'Block Timestamp', 'Miner ID', '# transactions', 'Block Size', 'Total Block Reward', 'Block Weight']
            else:
                raise ValueError(f"[ERRO] Esperado 9 colunas para Bitcoin, mas df4 tem {df4.shape[1]}")

        with pd.ExcelWriter(fname, engine='xlsxwriter') as writer:
            df1.to_excel(writer, sheet_name='InputConfig')
            df2.to_excel(writer, sheet_name='SimOutput')
            df3.to_excel(writer, sheet_name='Profit')
            df4.to_excel(writer, sheet_name='Chain')

    @staticmethod
    def reset():
        Statistics.totalBlocks = 0
        Statistics.totalUncles = 0
        Statistics.mainBlocks = 0
        Statistics.uncleBlocks = 0
        Statistics.staleBlocks = 0
        Statistics.uncleRate = 0
        Statistics.staleRate = 0
        Statistics.blockData = []

    @staticmethod
    def reset2():
        Statistics.blocksResults = []
        Statistics.profits = [[0 for _ in range(7)] for _ in range(p.Runs * len(p.NODES))]
        Statistics.index = 0
        Statistics.chain = []
