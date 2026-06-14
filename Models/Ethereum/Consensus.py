import numpy as np
from InputsConfig import InputsConfig as p
from Models.Ethereum.Node import Node
from Models.Consensus import Consensus as BaseConsensus
import random

class Consensus(BaseConsensus):
    """Ethereum PoW consensus.

    Bug in original: Protocol() called expovariate(hashPower), ignoring p.Binterval.
    With simtime=5000s and interval=60s this produced ~5,000 blocks instead of ~83.
    Fix: expovariate(miner_share / Binterval) so mean inter-block time equals Binterval.
    """

    def Protocol(miner):
        """Return seconds until this miner finds the next block."""
        total_hashpower = sum(node.hashPower for node in p.NODES)
        miner_share = miner.hashPower / total_hashpower

        # Mean time per miner = Binterval / miner_share
        # e.g. 5 equal nodes, Binterval=60s → each mines every 300s → 1 block/60s overall
        return random.expovariate(miner_share / p.Binterval)

    def fork_resolution():
        BaseConsensus.global_chain = []  # Reset global chain
        potential_uncles = []

        lengths = [node.blockchain_length() for node in p.NODES]
        max_length = max(lengths)

        longest_chain_nodes = [node for node in p.NODES if node.blockchain_length() == max_length]

        # Collect miner IDs, skipping any None values
        miner_ids = []
        for node in longest_chain_nodes:
            last_blk = node.last_block()
            if last_blk and last_blk.miner is not None:
                miner_ids.append(last_blk.miner)

        # Tiebreaker: pick the miner that appears most often
        chosen_miner = None
        if miner_ids:
            chosen_miner = np.argmax(np.bincount(miner_ids))

        for node in longest_chain_nodes:
            if node.last_block() and node.last_block().miner == chosen_miner:
                BaseConsensus.global_chain.extend(node.blockchain)
                break

        for node in p.NODES:
            if node.blockchain_length() != max_length:
                potential_uncles.append(node.last_block())
        p.uncles = potential_uncles
