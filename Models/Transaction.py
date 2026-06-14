# [OK] FULL GPU-OPTIMIZED VERSION - Transaction.py (LightTransaction and FullTransaction)

import cupy as cp
import copy
from InputsConfig import InputsConfig as p
from Models.Network import Network
from metalog import metalog

class Transaction(object):
    def __init__(self, id=0, timestamp=0 or [], sender=0, to=0, value=0, size=0.000505, weight=0, fee=0):
        self.id = id
        self.timestamp = timestamp
        self.sender = sender
        self.to = to
        self.value = value
        self.size = size
        self.weight = weight
        self.fee = fee


class LightTransaction():
    pending_transactions = []

    m = 0.2484
    q = 0.1539
    static_block_header_size = 0.000080

    @staticmethod
    def estimate_block_propagation_time(block_size):
        return LightTransaction.m * block_size + LightTransaction.q

    @staticmethod
    def create_transactions():
        LightTransaction.pending_transactions = []
        pool = LightTransaction.pending_transactions
        Psize = int(p.Tn * p.Binterval)

        # GPU Batch generation
        tx_ids = cp.random.randint(0, int(1e12), size=Psize, dtype=cp.int64)
        senders = cp.random.choice([node.id for node in p.NODES], size=Psize)
        receivers = cp.random.choice([node.id for node in p.NODES], size=Psize)
        sizes = cp.random.exponential(scale=p.Tsize, size=Psize)
        fees = cp.random.exponential(scale=p.Tfee, size=Psize)

        sample_data = cp.array(p.basedata_size_over_total_tx_size_per_segwit_tx)
        metalog_distribution = metalog.fit(x=sample_data.get(), boundedness='b', bounds=[0, 1], term_limit=5)

        # Bernoulli SegWit check via binomial GPU
        segwit_flags = cp.random.binomial(1, p.segwit_prob, size=Psize)
        count_segwit = cp.sum(segwit_flags).item()

        for i in range(Psize):
            tx = Transaction()
            tx.id = int(tx_ids[i])
            tx.sender = int(senders[i])
            tx.to = int(receivers[i])
            tx.size = float(sizes[i])
            tx.fee = float(fees[i])

            if segwit_flags[i]:
                basedata_size = float(tx.size * metalog.r(m=metalog_distribution, n=1, term=5)[0])
                tx.weight = basedata_size * 3 + tx.size
            else:
                tx.weight = 4 * tx.size

            pool.append(tx)

        print(f"\nPERCENTAGE SEGWIT TX POOL: {count_segwit / Psize}")

        # GPU shuffle workaround
        indices = cp.arange(Psize)
        cp.random.shuffle(indices)
        LightTransaction.pending_transactions = [pool[int(i)] for i in indices.get()]

    @staticmethod
    def execute_transactions(IsSegWitNode):
        transactions = []
        size = LightTransaction.static_block_header_size
        count = 0
        block_propagation_time = 0

        if IsSegWitNode:
            weight = 0
            block_weight = p.Bweight
            sorted_pool = sorted(LightTransaction.pending_transactions, key=lambda tx: 4 * tx.fee / tx.weight, reverse=True)

            while count < len(sorted_pool):
                tx = sorted_pool[count]
                if block_weight >= tx.weight:
                    block_weight -= tx.weight
                    transactions.append(tx)
                    size += tx.size
                    weight += tx.weight
                count += 1

            block_propagation_time = LightTransaction.estimate_block_propagation_time(size)
            return transactions, size, weight, block_propagation_time

        blocksize = p.Bsize
        sorted_pool = sorted(LightTransaction.pending_transactions, key=lambda tx: tx.fee / tx.size, reverse=True)

        while count < len(sorted_pool):
            tx = sorted_pool[count]
            if blocksize >= tx.size:
                blocksize -= tx.size
                transactions.append(tx)
                size += tx.size
            count += 1

        block_propagation_time = LightTransaction.estimate_block_propagation_time(size)
        return transactions, size, 0, block_propagation_time



class FullTransaction():
    m = 0.2484
    q = 0.1539
    static_block_header_size = 0.000080

    @staticmethod
    def estimate_block_propagation_time(block_size):
        return FullTransaction.m * block_size + FullTransaction.q

    @staticmethod
    def create_transactions():
        Psize = int(p.Tn * p.simTime)

        tx_ids = cp.random.randint(0, int(1e12), size=Psize, dtype=cp.int64)
        creation_times = cp.random.randint(0, p.simTime, size=Psize)
        senders = cp.random.choice([node.id for node in p.NODES], size=Psize)
        receivers = cp.random.choice([node.id for node in p.NODES], size=Psize)
        sizes = cp.random.exponential(scale=p.Tsize, size=Psize)
        fees = cp.random.exponential(scale=p.Tfee, size=Psize)

        sample_data = cp.array(p.basedata_size_over_total_tx_size_per_segwit_tx)
        metalog_distribution = metalog.fit(x=sample_data.get(), boundedness='b', bounds=[0, 1], term_limit=5)

        segwit_flags = cp.random.binomial(1, p.segwit_prob, size=Psize)
        count_segwit = cp.sum(segwit_flags).item()

        for i in range(Psize):
            tx = Transaction()
            tx.id = int(tx_ids[i])
            tx.timestamp = [int(creation_times[i]), int(creation_times[i])]
            sender = p.NODES[cp.random.randint(0, len(p.NODES))]
            tx.sender = int(sender.id)
            tx.to = int(receivers[i])
            tx.size = float(sizes[i])

            if segwit_flags[i]:
                basedata_size = float(tx.size * metalog.r(m=metalog_distribution, n=1, term=5)[0])
                tx.weight = basedata_size * 3 + tx.size
            else:
                tx.weight = 4 * tx.size

            tx.fee = float(fees[i])

            sender.transactionsPool.append(tx)
            FullTransaction.transaction_prop(tx)

        print(f"\nPERCENTAGE SEGWIT TX POOL: {count_segwit / Psize}")

    @staticmethod
    def transaction_prop(tx):
        for i in p.NODES:
            if tx.sender != i.id:
                t = copy.deepcopy(tx)
                t.timestamp[1] = t.timestamp[1] + Network.tx_prop_delay()
                i.transactionsPool.append(t)

    @staticmethod
    def sortFunctionSegWit(p):
        return 4 * p.fee / p.weight

    @staticmethod
    def sortFunctionLegacy(p):
        return p.fee / p.size

    @staticmethod
    def execute_transactions(miner, currentTime, IsSegWitNode):
        transactions = []
        size = LightTransaction.static_block_header_size
        count = 0
        block_propagation_time = 0

        if IsSegWitNode:
            weight = 0
            block_weight = p.Bweight
            miner.transactionsPool.sort(key=FullTransaction.sortFunctionSegWit, reverse=True)

            while count < len(miner.transactionsPool):
                tx = miner.transactionsPool[count]
                if block_weight >= tx.weight and tx.timestamp[1] <= currentTime:
                    block_weight -= tx.weight
                    transactions.append(tx)
                    size += tx.size
                    weight += tx.weight
                count += 1

            block_propagation_time = FullTransaction.estimate_block_propagation_time(size)
            return transactions, size, weight, block_propagation_time

        blocksize = p.Bsize
        miner.transactionsPool.sort(key=FullTransaction.sortFunctionLegacy, reverse=True)

        while count < len(miner.transactionsPool):
            tx = miner.transactionsPool[count]
            if blocksize >= tx.size and tx.timestamp[1] <= currentTime:
                blocksize -= tx.size
                transactions.append(tx)
                size += tx.size
            count += 1

        block_propagation_time = FullTransaction.estimate_block_propagation_time(size)
        return transactions, size, 0, block_propagation_time
