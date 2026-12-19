from data_loader import load_data
from qiskit.circuit.library import zz_feature_map
from qiskit.circuit import ParameterVector
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from sklearn.svm import SVC
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def noise_test():
    A,B,a,b=load_data('moons')
    X=np.vstack([A,B])
    n=len(A)
    fm=zz_feature_map(2,reps=2,entanglement='linear')
    u,v=ParameterVector('u',2),ParameterVector('v',2)
    pair=fm.assign_parameters(u)
    pair.barrier()
    pair.compose(fm.assign_parameters(v).inverse(),inplace=True)
    pair.measure_all()
    pair=transpile(pair,basis_gates=['cx','rz','sx','x'],optimization_level=0)
    assert pair.count_ops()['cx']==8
    noise=NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(.015,2),['cx'])
    noise.add_all_qubit_readout_error(ReadoutError([[.97,.03],[.03,.97]]))
    sim=AerSimulator(method='density_matrix',max_parallel_threads=2)
    # Measure self-overlaps too. Mirror the lower triangle for a symmetric SVM kernel.
    pairs=[(i,j) for i in range(len(X)) for j in range(min(i+1,n))]
    pairs.extend((i,i) for i in range(n,len(X)))
    rows=[]
    for mode,model in [('Shots',None),('Noisy',noise)]:
        K=np.zeros((len(X),len(X)))
        for start in range(0,len(pairs),150):
            batch=pairs[start:start+150]
            circuits=[pair.assign_parameters(dict(zip([*u,*v],[*X[i],*X[j]]))) for i,j in batch]
            counts=sim.run(circuits,shots=2048,noise_model=model,seed_simulator=42+start).result().get_counts()
            for (i,j),c in zip(batch,counts):
                K[i,j]=K[j,i]=c.get('00',0)/2048
        d=K.diagonal()
        assert d.min()>0
        if model is None: assert np.allclose(d,1)
        for label,M in [(mode,K)]+([('Normalized',K/np.sqrt(np.outer(d,d)))] if model else []):
            if label=='Normalized': assert np.allclose(M.diagonal(),1)
            score=SVC(kernel='precomputed').fit(M[:n,:n],a).score(M[n:,:n],b)
            rows.append([label,M.diagonal().mean(),score])
            np.savez('results/moons_'+label+'.npz',train=M[:n,:n],test=M[n:,:n],diagonal=M.diagonal())
    table=pd.DataFrame(rows,columns=['Mode','Mean diagonal','Accuracy'])
    table.to_csv('results/noise.csv',index=False)
    print(table)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,col in zip(axs,table.columns[1:]):
        bars=ax.bar(table.Mode,table[col],color=['#153851','#c16037','#087a73'])
        ax.bar_label(bars,fmt='%.3f')
        ax.set(ylim=(0,1.14),title=col)
    fig.suptitle('Moons   |   2,048 shots per pair, 30 test samples')
    fig.savefig('results/noise.png',dpi=150)
    plt.close(fig)
if __name__=='__main__': noise_test()
