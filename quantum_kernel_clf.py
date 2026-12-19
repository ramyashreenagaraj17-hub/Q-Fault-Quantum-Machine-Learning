import numpy as np
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector,Pauli
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.algorithms import QSVC

class RecordedKernel(FidelityQuantumKernel):
    # Keep the exact matrices passed to the SVM for inspection.
    def evaluate(self,x_vec,y_vec=None):
        matrix=super().evaluate(x_vec,y_vec)
        if y_vec is None or np.array_equal(x_vec,y_vec): self.train=matrix
        else: self.test=matrix
        return matrix

def kernel_model(fm,A,a):
    sampler=StatevectorSampler(default_shots=1024,seed=42)
    k=RecordedKernel(feature_map=fm,fidelity=ComputeUncompute(sampler=sampler),
                     max_circuits_per_job=256)
    return QSVC(quantum_kernel=k).fit(A,a),k

def project(fm,X):
    # One local Bloch vector (X, Y, Z) for each of the four qubits.
    vectors=[]
    for x in X:
        state=Statevector.from_instruction(fm.assign_parameters(x))
        vectors.append([state.expectation_value(Pauli(axis),[i]).real
                        for i in range(fm.num_qubits) for axis in 'XYZ'])
    return np.array(vectors)
