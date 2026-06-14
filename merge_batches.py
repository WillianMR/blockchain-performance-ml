import glob
import pandas as pd

config_files = glob.glob('output/config_batch_*.csv')
results_files = glob.glob('output/results_batch_*.csv')

final_config = pd.concat([pd.read_csv(f) for f in config_files], ignore_index=True)
final_results = pd.concat([pd.read_csv(f) for f in results_files], ignore_index=True)

final_config.to_excel('output/Final_BlockSim_Config.xlsx', index=False)
final_results.to_excel('output/Final_BlockSim_Results.xlsx', index=False)