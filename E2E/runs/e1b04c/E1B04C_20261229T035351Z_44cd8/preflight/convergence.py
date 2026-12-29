from .common import *

def stop(t,method,tol):
    if method in 'ABCD':return dict(A=10,B=20,C=30,D=50)[method],True
    y=t.train_mse.to_numpy()
    for n in range(12,len(y)):
        if all((y[k-5]-y[k])/y[k-5]<tol for k in range(n-2,n+1)):
            if method=='E' or (t.backtracks.iloc[n-4:n+1].mean()>=1 and t.g_norm.iloc[n]<=.25*t.g_norm.iloc[0]):
                return n,True
    return len(y)-1,False

