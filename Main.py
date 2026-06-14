# [OK] MAIN COMPLETO - SALVANDO SAÍDAS EM PASTA 'results/'

from InputsConfig import InputsConfig as p
from Event import Event, Queue
from Scheduler import Scheduler
from Statistics import Statistics
from datetime import datetime
import os

if p.model == 3:
    from Models.AppendableBlock.BlockCommit import BlockCommit
    from Models.Consensus import Consensus
    from Models.AppendableBlock.Transaction import FullTransaction as FT
    from Models.AppendableBlock.Node import Node
    from Models.Incentives import Incentives
    from Models.AppendableBlock.Statistics import Statistics
    from Models.AppendableBlock.Verification import Verification

elif p.model == 2:
    from Models.Ethereum.BlockCommit import BlockCommit
    from Models.Ethereum.Consensus import Consensus
    from Models.Ethereum.Transaction import LightTransaction as LT, FullTransaction as FT
    from Models.Ethereum.Node import Node
    from Models.Ethereum.Incentives import Incentives

elif p.model == 1:
    from Models.Bitcoin.BlockCommit import BlockCommit
    from Models.Bitcoin.Consensus import Consensus
    from Models.Transaction import LightTransaction as LT, FullTransaction as FT
    # Optional mining strategies:
    # from Models.Proaction_no_threshold import LightTransaction as LT, FullTransaction as FT
    # from Models.Evilaction_no_threshold import LightTransaction as LT, FullTransaction as FT
    from Models.Bitcoin.Node import Node
    from Models.Incentives import Incentives

elif p.model == 0:
    from Models.BlockCommit import BlockCommit
    from Models.Consensus import Consensus
    from Models.Transaction import LightTransaction as LT, FullTransaction as FT
    from Models.Node import Node
    from Models.Incentives import Incentives


########################################################## Start Simulation ##############################################################

def main():
    # [OK] Criar a pasta 'results' para salvar os Excel
    results_folder = "results_main"
    os.makedirs(results_folder, exist_ok=True)

    for i in range(p.Runs):
        clock = 0  # set clock to 0 at the start of the simulation

        if p.hasTrans:
            if p.Ttechnique == "Light":
                LT.create_transactions()  # generate pending transactions
            elif p.Ttechnique == "Full":
                FT.create_transactions()  # generate pending transactions

        Node.generate_gensis_block()  # generate the genesis block for all miners
        BlockCommit.generate_initial_events()

        while not Queue.isEmpty() and clock <= p.simTime:
            next_event = Queue.get_next_event()
            clock = next_event.time  # move clock to the time of the event
            BlockCommit.handle_event(next_event)
            Queue.remove_event(next_event)

        if p.model == 3:
            BlockCommit.process_gateway_transaction_pools()

            if i == 0 and p.VerifyImplemetation:
                Verification.perform_checks()

        Consensus.fork_resolution()  # apply the longest chain to resolve the forks
        Incentives.distribute_rewards()
        Statistics.calculate()

        if p.model == 3:
            Statistics.print_to_excel(i, True)
            Statistics.reset()
        else:
            Statistics.reset()  # reset all variables used to calculate the results
            Node.resetState()  # reset all the states (blockchains) for all nodes

            # [OK] Nome do arquivo e caminho completo para pasta 'results'
            today = datetime.now()
            fname = today.strftime("%d_%m_%Y_%H_%M_%S_%f") + ".xlsx"
            full_path = os.path.join(results_folder, fname)

            # [OK] Salvar resultados na pasta 'results'
            Statistics.print_to_excel(full_path)

            # Reset profits for next run
            Statistics.reset2()


######################################################## Run Main method #####################################################################
if __name__ == '__main__':
    main()
