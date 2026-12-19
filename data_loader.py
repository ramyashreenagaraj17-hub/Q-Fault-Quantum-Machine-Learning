import numpy as np
from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

def split_data(name):
    if name == 'moons':
        X,y=make_moons(120,noise=.15,random_state=42)
    elif name=='circles':
        X,y=make_circles(120,noise=.10,factor=.5,random_state=42)
    else:
        assert name=='wine'
        X,y=load_wine(return_X_y=True)
        X,y=X[y<2],y[y<2]
    A,B,a,b=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    return A,B,a,b

def transform_data(A,B):
    # Learn every transformation on training data only.
    if A.shape[1]>4:
        for transform in [StandardScaler(), PCA(n_components=4)]:
            A=transform.fit_transform(A)
            B=transform.transform(B)
    scale=MinMaxScaler((0,np.pi),clip=True)
    return scale.fit_transform(A),scale.transform(B)

def load_data(name):
    A,B,a,b=split_data(name)
    return *transform_data(A,B),a,b
