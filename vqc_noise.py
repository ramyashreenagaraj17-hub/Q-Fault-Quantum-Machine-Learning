import pandas as pd
import numpy as np
from data_loader import load_data
from qiskit import transpile
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

def vqc_noise():
    _,B,_,b=load_data('moons')
    fmap=zz_feature_map(2,reps=2,entanglement='linear')
    trained=real_amplitudes(2,reps=3).assign_parameters(np.load('results/moons_weights.npy'))
    circuits=[]
    for x in B:
        c=fmap.assign_parameters(x).compose(trained)
        c.measure_all()
        circuits.append(c)
    circuits=transpile(circuits,basis_gates=['sx','x','rz','cx'],optimization_level=0,num_processes=1)
    noise=NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(.015,2),['cx'])
    noise.add_all_qubit_readout_error(ReadoutError([[.97,.03],[.03,.97]]))
    sim=AerSimulator(method='density_matrix',max_parallel_threads=2)
    rows=[]
    for label,model in [('Shots',None),('Noisy',noise)]:
        counts=sim.run(circuits,shots=2048,seed_simulator=42,noise_model=model).result().get_counts()
        # Qiskit Machine Learning 0.9 VQC assigns class k modulo 2 to measured integer k.
        pred=[int(sum(v for key,v in c.items() if int(key,2)%2)>1024) for c in counts]
        rows.append([label,sum(np.array(pred)==b),np.mean(np.array(pred)==b)])
    table=pd.DataFrame(rows,columns=['Mode','Correct','Accuracy'])
    table.to_csv('results/vqc_noise.csv',index=False)
    print(table)
if __name__=='__main__': vqc_noise()
