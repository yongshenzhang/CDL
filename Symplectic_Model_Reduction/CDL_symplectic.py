import numpy as np
from .IST_Brockett_CDL import CDL


def Jmul(X):
    n = X.shape[0]//2
    return np.concatenate((X[n:],-X[:n]),axis=0)


def mulJ(X):
    r = X.shape[1]//2
    return np.concatenate((-X[:,r:],X[:,:r]),axis=1)


class CDL_symplectic(CDL):
    def __init__(self,var_shape,f,g,gamma,*args,**kwargs):
        super().__init__(var_shape,None,f,g,gamma,1.0,*args,**kwargs)
        r = var_shape[1]//2
        self.J = np.block([[np.zeros((r,r)),np.eye(r)],
                           [-np.eye(r),np.zeros((r,r))]])

    def C(self,X):
        return X.T@Jmul(X)-self.J

    def calA(self,X,CX):
        return X+0.5*mulJ(X)@CX

    def DcalA(self,X,H,JX=None,Q=None):
        if JX is None:
            JX = Jmul(X)
        if Q is None:
            Q = X.T@JX
        S = H.T@JX
        return 1.5*H+0.5*(mulJ(H)@Q+mulJ(X)@(S-S.T))

    def DcalA_adj(self,X,H,JX=None,Q=None):
        if JX is None:
            JX = Jmul(X)
        if Q is None:
            Q = X.T@JX
        S = X.T@H
        return H@(1.5*self.Ip+0.5*mulJ(Q))+0.5*JX@(mulJ(S.T)+Jmul(S))

    def gun(self,X,return_constraint=False):
        JX = Jmul(X)
        Q = X.T@JX
        CX = Q-self.J
        H = self.DcalA_adj(X,self.g(self.calA(X,CX)),JX,Q)
        field = self.DcalA(X,H,JX,Q)-2*self.gamma*(JX@CX)
        return (field,CX) if return_constraint else field
