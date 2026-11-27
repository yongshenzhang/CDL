"""CDL for X.T A X=J, with symmetric signature matrix J (J^2=I)."""
import numpy as np
from .IST_Brockett_CDL import CDL


class CDL_J(CDL):
    def __init__(self, var_shape, A, J, f, g, gamma, Lf, *args, **kwargs):
        super().__init__(var_shape, A, f, g, gamma, Lf, *args, **kwargs)
        self.A = A
        self.J = J

    def C(self, X):
        # Physical residual. The manuscript residual is C(X) @ J.
        return X.T @ self.A @ X - self.J

    def calA(self, X, CX):
        return X - 0.5*X @ self.J @ CX

    def DcalA(self, X, H, AX=None, Q=None):
        if AX is None:
            AX = self.A @ X
        if Q is None:
            Q = X.T @ AX
        S = H.T @ AX
        return 1.5*H - 0.5*(H @ self.J @ Q
                + X @ self.J @ (S + S.T))

    def DcalA_adj(self, X, H, AX=None, Q=None):
        if AX is None:
            AX = self.A @ X
        if Q is None:
            Q = X.T @ AX
        S = self.J @ (X.T @ H)
        return H @ (1.5*self.Ip - 0.5*Q @ self.J) - 0.5*AX @ (
                S + S.T)

    def gun(self, X):
        AX = self.A @ X
        Q = X.T @ AX
        CX = Q-self.J
        H = self.DcalA_adj(X, self.g(self.calA(X, CX)), AX, Q)
        return self.DcalA(X, H, AX, Q) + (2*self.gamma)*(AX @ CX)
