import numpy as np
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA

def train_vqc(fm,A,a):
    ansatz=real_amplitudes(A.shape[1],reps=3)
    history=[]
    model=VQC(feature_map=fm,ansatz=ansatz,
              sampler=StatevectorSampler(default_shots=1024,seed=42),
              initial_point=np.random.default_rng(42).normal(size=ansatz.num_parameters),
              optimizer=COBYLA(maxiter=150),
              callback=lambda weights,loss: history.append(float(loss)))
    model.fit(A,a)
    assert len(history)>1 and np.isfinite(history).all()
    return model,history
