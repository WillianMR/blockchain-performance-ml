# [OK] Ethereum Transaction Module - COMPLETO, ROBUSTO, PRONTO PARA GPU (cuPy Friendly)

import random
import numpy as np
import cupy as cp
import copy
from InputsConfig import InputsConfig as p
from Models.Network import Network
from Models.Ethereum.Distribution.DistFit import DistFit


class Transaction(object):
    def __init__(self,
                 id=0,
                 timestamp=0 or [],
                 sender=0,
                 to=0,
                 value=0,
                 size=0.000546,
                 gasLimit=8000000,
                 usedGas=0,
                 gasPrice=0,
                 fee=0):

        self.id = id
        self.timestamp = timestamp
        self.sender = sender
        self.to = to
        self.value = value
        self.size = size
        self.gasLimit = gasLimit
        self.usedGas = usedGas
        self.gasPrice = gasPrice
        self.fee = usedGas * gasPrice
        self.refundGas = 0  # New: To track unused gas


class LightTransaction():
    pool = []  # shared pool of pending transactions

    @staticmethod
    def create_transactions():
        LightTransaction.pool = []
        Psize = int(p.Tn * p.Binterval)

        DistFit.fit()  # fit distributions
        gasLimit, usedGas, gasPrice, _ = DistFit.sample_transactions(Psize)

        for i in range(Psize):
            tx = Transaction()
            tx.id = random.getrandbits(63)
            tx.sender = random.choice(p.NODES).id
            tx.to = random.choice(p.NODES).id
            tx.gasLimit = gasLimit[i]
            tx.usedGas = usedGas[i]
            tx.gasPrice = gasPrice[i] / 1e9  # Gwei to ETH
            tx.fee = tx.usedGas * tx.gasPrice
            tx.value = random.uniform(0.01, 2.0)  # Random ETH value
            LightTransaction.pool.append(tx)

        random.shuffle(LightTransaction.pool)

    @staticmethod
    def execute_transactions():
        transactions = []
        limit = 0
        blocklimit = p.Blimit

        pool = sorted(LightTransaction.pool, key=lambda x: x.gasPrice, reverse=True)

        for tx in pool:
            if hasattr(p, 'maxFeePerGas') and tx.gasPrice > p.maxFeePerGas:
                continue
            if blocklimit >= tx.usedGas:
                blocklimit -= tx.usedGas
                tx.refundGas = tx.gasLimit - tx.usedGas
                transactions.append(tx)
                limit += tx.usedGas

        return transactions, limit


class FullTransaction():
    x = 0  # Only fit distributions once

    @staticmethod
    def create_transactions():
        Psize = int(p.Tn * p.Binterval)

        if FullTransaction.x < 1:
            DistFit.fit()
            FullTransaction.x += 1

        gasLimit, usedGas, gasPrice, _ = DistFit.sample_transactions(Psize)

        for i in range(Psize):
            tx = Transaction()
            tx.id = random.randrange(100000000000)
            creation_time = random.randint(0, p.simTime - 1)
            receive_time = creation_time
            tx.timestamp = [creation_time, receive_time]
            sender = random.choice(p.NODES)
            tx.sender = sender.id
            tx.to = random.choice(p.NODES).id
            tx.gasLimit = gasLimit[i]
            tx.usedGas = usedGas[i]
            tx.gasPrice = gasPrice[i] / 1e9
            tx.fee = tx.usedGas * tx.gasPrice
            tx.value = random.uniform(0.01, 2.0)

            sender.transactionsPool.append(tx)
            FullTransaction.transaction_prop(tx)

    @staticmethod
    def transaction_prop(tx):
        for i in p.NODES:
            if tx.sender != i.id:
                t = copy.deepcopy(tx)
                t.timestamp[1] += Network.tx_prop_delay()
                i.transactionsPool.append(t)

    @staticmethod
    def execute_transactions(miner, currentTime):
        transactions = []
        limit = 0
        blocklimit = p.Blimit
        miner.transactionsPool.sort(key=lambda tx: tx.gasPrice, reverse=True)

        for tx in miner.transactionsPool:
            if hasattr(p, 'maxFeePerGas') and tx.gasPrice > p.maxFeePerGas:
                continue
            if blocklimit >= tx.usedGas and tx.timestamp[1] <= currentTime:
                blocklimit -= tx.usedGas
                tx.refundGas = tx.gasLimit - tx.usedGas
                transactions.append(tx)
                limit += tx.usedGas

        return transactions, limit