"""Run after main.py. Reject incomplete results and inconsistent counts."""
from pathlib import Path
import numpy as np
import pandas as pd
from data_loader import load_data
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def validate():
    root=Path('results')
    table=pd.read_csv(root/'scores.csv')
    assert len(table)==13 and not table.duplicated(['Dataset','Model']).any()
    assert np.allclose(table.Correct/table.Test,table.Accuracy)
    counts=pd.read_csv(root/'counts.csv',index_col=0,dtype=str).astype(int)
    assert (counts.sum()==1024).all() and counts.iloc[:,0].max()==1024
    for name in ['moons','circles','wine']:
        A,B,a,b=load_data(name)
        assert A.min()>=0 and A.max()<=np.pi and B.min()>=0 and B.max()<=np.pi
        if name=='wine':
            assert A.shape==(97,4) and B.shape==(33,4)
        else:
            assert A.shape==(90,2) and B.shape==(30,2)
            assert (root/f'{name}_boundaries.png').stat().st_size>1000
        M=np.load(root/f'{name}_kernel.npz')
        assert np.array_equal(M['y_train'],a) and np.array_equal(M['y_test'],b)
        K,T=M['train'],M['test']
        assert K.shape==(len(a),len(a)) and T.shape==(len(b),len(a))
        assert np.allclose(K,K.T) and np.linalg.eigvalsh(K).min()>-1e-7
        pred=SVC(kernel='precomputed').fit(K,a).predict(T)
        reported=table.loc[(table.Dataset==name)&(table.Model=='QSVC'),'Accuracy'].item()
        assert np.isclose(accuracy_score(b,pred),reported)
        losses=pd.read_csv(root/f'{name}_loss.csv').loss
        assert 1<len(losses)<=150 and np.isfinite(losses).all()
        assert np.load(root/f'{name}_weights.npy').size==4*A.shape[1]
        print(name,'passed:',len(losses),'loss evaluations, train',K.shape,'test',T.shape)
    raw=np.load(root/'moons_Noisy.npz')
    norm=np.load(root/'moons_Normalized.npz')
    d=raw['diagonal']
    assert d.mean()<1 and np.allclose(norm['diagonal'],1)
    assert np.allclose(raw['test']/np.sqrt(np.outer(d[90:],d[:90])),norm['test'])
    assert np.allclose(raw['train']/np.sqrt(np.outer(d[:90],d[:90])),norm['train'])
    assert len(pd.read_csv(root/'vqc_noise.csv'))==2
    print('Circuit counts, QSVC replay and noise normalization passed.')
if __name__=='__main__': validate()
