import cupy as cp
from InputsConfig import InputsConfig as p
from Models.Bitcoin.Node import Node
from Models.Consensus import Consensus as BaseConsensus

class Consensus(BaseConsensus):
    """
    GPU-accelerated PoW consensus using CuPy
    """

    @staticmethod
    def Protocol(miner):
        # [OK] Usando CuPy para geração da distribuição exponencial (GPU)
        total_hashpower = sum([node.hashPower for node in p.NODES])
        hash_power_fraction = miner.hashPower / total_hashpower
        time_to_mine = cp.random.exponential(scale=(1 / (hash_power_fraction * (1 / p.Binterval))))
        return time_to_mine.item()  # Converte de CuPy scalar para Python float

    @staticmethod
    def fork_resolution():
        BaseConsensus.global_chain = []  # reset the global chain

        # [OK] GPU array com os tamanhos da blockchain
        blockchain_lengths = cp.array([node.blockchain_length() for node in p.NODES])
        max_length = cp.max(blockchain_lengths)

        # Encontra IDs dos nodes com o blockchain mais longo
        candidates = [node for node in p.NODES if node.blockchain_length() == max_length.get()]

        # [OK] Se só um candidato, ele vence
        if len(candidates) == 1:
            winner_node = candidates[0]
        else:
            # [OK] Caso de empate - votação por mineradores
            miners = []
            for node in candidates:
                last_blk = node.last_block()
                if last_blk and last_blk.miner is not None:
                    miners.append(last_blk.miner)
                else:
                    miners.append(0)  # fallback se minerador inválido
            
            # GPU bincount para determinar o minerador dominante
            miners_gpu = cp.array(miners, dtype=cp.int32)
            counts = cp.bincount(miners_gpu)
            winning_miner = int(cp.argmax(counts).get())

            # Escolhe o node cujo último bloco foi minerado pelo vencedor
            winner_node = next((node for node in candidates if node.last_block() and node.last_block().miner == winning_miner), candidates[0])

        # [OK] Monta a cadeia final escolhida
        for blk in winner_node.blockchain:
            BaseConsensus.global_chain.append(blk)
