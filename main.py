from bandwidth import bandwidth
from vqc_noise import vqc_noise
from pathlib import Path
import pandas as pd
from benchmark_qml import run,circuit_check
from noise_test import noise_test

if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    circuit_check()
    pd.concat([run(d) for d in ['moons','circles','wine']]).to_csv('results/scores.csv',index=False)
    noise_test()
    vqc_noise()
    bandwidth()
