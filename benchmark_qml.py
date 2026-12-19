import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from time import perf_counter
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from data_loader import load_data
from quantum_kernel_clf import kernel_model,project
from vqc_clf import train_vqc

def run(name):
    A,B,a,b=load_data(name)
    fm=zz_feature_map(A.shape[1],reps=2,entanglement='linear')
    rows=[]
    def score(label,predict):
        start=perf_counter()
        pred=np.asarray(predict()).ravel()
        ms=1000*(perf_counter()-start)/len(b)
        assert pred.shape==b.shape
        rows.append([name,label,len(a),len(b),int(sum(b==pred)),accuracy_score(b,pred),
                     f1_score(b,pred,zero_division=0),ms])
        print(rows[-1],flush=True)
    linear=SVC(kernel='linear').fit(A,a)
    rbf=SVC(kernel='rbf').fit(A,a)
    score('Linear SVM',lambda:linear.predict(B))
    score('RBF SVM',lambda:rbf.predict(B))
    vqc,loss=train_vqc(fm,A,a)
    score('VQC',lambda:vqc.predict(B))
    np.save('results/'+name+'_weights.npy',vqc.weights)
    np.savetxt('results/'+name+'_loss.csv',loss,header='loss',comments='')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.plot(np.arange(1,len(loss)+1),loss,color='#067971')
    ax.set(xlabel='Objective evaluation',ylabel='Cross-entropy loss',
           title=f'{name.title()} VQC   |   test accuracy {rows[-1][5]:.1%}')
    fig.savefig('results/'+name+'_loss.png',dpi=150)
    plt.close(fig)
    q,k=kernel_model(fm,A,a)
    score('QSVC',lambda:q.predict(B))
    K=k.train
    assert K.shape==(len(a),len(a)) and k.test.shape==(len(b),len(a))
    assert np.allclose(K,K.T)
    target=np.outer(2*a-1,2*a-1)
    alignment=(K*target).sum()/(np.linalg.norm(K)*np.linalg.norm(target))
    np.savez('results/'+name+'_kernel.npz',train=K,test=k.test,y_train=a,y_test=b,alignment=alignment)
    order=np.argsort(a)
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
    fig.colorbar(ax.imshow(K[np.ix_(order,order)],vmin=0,vmax=1),ax=ax)
    ax.axhline(sum(a==0)-.5,color='white',lw=.8)
    ax.axvline(sum(a==0)-.5,color='white',lw=.8)
    ax.set(title=f'{name.title()}   |   kernel alignment {alignment:.3f}',xlabel='Training sample, sorted by class',ylabel='Training sample, sorted by class')
    fig.savefig('results/'+name+'_kernel.png',dpi=150)
    plt.close(fig)
    if name=='wine':
        projected=SVC(kernel='rbf').fit(project(fm,A),a)
        score('Projected kernel',lambda:projected.predict(project(fm,B)))
    else:
        boundaries(name,fm,A,B,a,b,rbf,q,vqc)
    table=pd.DataFrame(rows,columns=['Dataset','Model','Train','Test','Correct','Accuracy','F1','Inference_ms_per_sample'])
    table.to_csv('results/'+name+'.csv',index=False)
    return table

def boundaries(name,fm,A,B,a,b,rbf,q,vqc):
    grid=np.linspace(0,np.pi,30)
    xx,yy=np.meshgrid(grid,grid)
    X=np.c_[xx.ravel(),yy.ravel()]
    # For visualization only, use exact overlaps with the sampled model's learned coefficients.
    K=FidelityStatevectorKernel(feature_map=fm).evaluate(X,A[q.support_])
    labels=(K@q.dual_coef_[0]+q.intercept_[0]>0).astype(int)
    fig,axes=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
    for ax,title,z in zip(axes,['RBF SVM','QSVC (exact grid overlaps)','VQC'],
                          [rbf.predict(X),labels,vqc.predict(X)]):
        ax.contourf(xx,yy,z.reshape(xx.shape),levels=[-.5,.5,1.5],colors=['#cae6ee','#ffe0bc'])
        for data,y,marker in [(A,a,'o'),(B,b,'^')]:
            ax.scatter(*data.T,c=np.where(y==0,'#075577','#b74b09'),marker=marker,
                       edgecolors='white',linewidths=.6,s=40 if marker=='o' else 65)
        ax.set(title=title,xlabel='Scaled feature 1',ylabel='Scaled feature 2',aspect='equal')
    fig.suptitle(name.title()+'   |   circles show training points and triangles show test points')
    fig.savefig('results/'+name+'_boundaries.png',dpi=150)
    plt.close(fig)

def circuit_check():
    A,_,_,_=load_data('moons')
    fm=zz_feature_map(2,reps=2,entanglement='linear')
    result={}
    for j in [0,1]:
        qc=fm.assign_parameters(A[0])
        qc.compose(fm.assign_parameters(A[j]).inverse(),inplace=True)
        qc.measure_all()
        result[j]=StatevectorSampler(default_shots=1024,seed=42).run([qc]).result()[0].data.meas.get_counts()
    assert result[0]=={'00':1024}
    print(result)
    pd.DataFrame(result).fillna(0).astype(int).to_csv('results/counts.csv')
    fm.draw(output='text',fold=110,filename='results/feature_map.txt')
