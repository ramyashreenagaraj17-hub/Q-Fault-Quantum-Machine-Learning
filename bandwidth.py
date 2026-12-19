"""Exploratory feature scaling with a training-only selection rule."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from data_loader import load_data,split_data,transform_data

def bandwidth():
    rows=[]
    for name in ['moons','circles','wine']:
        A,B,a,b=load_data(name)
        raw=split_data(name)[0]
        fm=zz_feature_map(A.shape[1],reps=2,entanglement='linear')
        kernel=FidelityStatevectorKernel(feature_map=fm)
        cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
        results=[]
        for alpha in [0.3,0.5,0.7,1.0]:
            K=kernel.evaluate(alpha*A)
            values=[]
            for train,val in cv.split(A,a):
                T,V=transform_data(raw[train],raw[val])
                svc=SVC(kernel='precomputed').fit(kernel.evaluate(alpha*T),a[train])
                values.append(svc.score(kernel.evaluate(alpha*V,alpha*T),a[val]))
            results.append((np.mean(values),alpha,K))
        _,selected,_=max(results,key=lambda e:e[0])
        for score,alpha,K in results:
            test=None
            if alpha in [selected,1.0]:
                svc=SVC(kernel='precomputed').fit(K,a)
                test=svc.score(kernel.evaluate(alpha*B,alpha*A),b)
            rows.append([name,alpha,score,alpha==selected,test])
    table=pd.DataFrame(rows,columns=['Dataset','Scale','CV_accuracy','Selected','Test_accuracy'])
    table.to_csv('results/scale.csv',index=False)
    print(table.round(4).to_string(index=False))
if __name__=='__main__': bandwidth()
