"""Euclidean symplectic RGD/RCG and unregularized-objective CDF."""
import time
import numpy as np
import scipy.linalg as la
from .CDL_symplectic import CDL_symplectic, Jmul, mulJ


class RGD_symplectic(CDL_symplectic):
    name = 'RGD'

    def projection(self,X,H):
        Q = X.T@X
        S = -X.T@Jmul(H)
        Omega = la.solve_sylvester(Q,Q,S-S.T)
        Omega = 0.5*(Omega-Omega.T)
        return H-Jmul(X)@Omega

    def gun(self,X):
        return self.projection(X,self.g(X))

    def retraction(self,X,H):
        # Low-rank Cayley update, Gao et al., SIAM J. Optim. 2021.
        XJ = mulJ(X)
        F = H+0.5*XJ@(X.T@Jmul(H))
        U = np.concatenate((F,XJ),axis=1)
        VT = np.concatenate((-Jmul(XJ).T,-Jmul(F).T),axis=0)
        try:
            return X+U@la.solve(np.eye(2*self.k)-0.5*VT@U,VT@X)
        except la.LinAlgError:
            return None

    def solve(self, eta=1e-3, step=2, line=1, initial_point=None):
        time0 = time.perf_counter()
        x = initial_point.copy()
        G = self.gun(x)
        direction = -G
        eta0 = eta
        c, q = self.f(x), 1.0
        result = dict(solver=self.name, fval=[c], error=[np.linalg.norm(G)],
                      distance=[self.constraint(x)], stepsize=[], trial_stepsize=[],
                      raw_stepsize=[], backtracks=[], time=[time.perf_counter()-time0],
                      iter=0, stop_reason='')
        raw_eta = eta
        for k in range(self._maxiter):
            if result['error'][-1] <= self._mingradnorm and result['distance'][-1] <= self.minfeas:
                result['stop_reason'] = 'Stationarity and feasibility tolerances reached.'
                break
            if time.perf_counter()-time0 >= self._maxtime:
                result['stop_reason'] = 'Maximum time reached.'
                break
            slope = np.sum(G*direction)
            if self.name == 'RCG' and slope >= -1e-3*np.sum(G*G):
                direction = -G
                slope = -np.sum(G*G)
            trial_eta = np.clip(raw_eta, self.bb_lower_factor/self.Lf,
                                self.bb_upper_factor/self.Lf)
            eta = trial_eta
            accepted = False
            for j in range(50):
                x_new = self.retraction(x, eta*direction)
                if x_new is not None:
                    f_new = self.f(x_new)
                    if f_new <= c+1e-4*eta*slope:
                        accepted = True
                        break
                eta *= 0.5
            if not accepted:
                result['stop_reason'] = 'Line search failed.'
                break
            G_new = self.gun(x_new)
            if self.name == 'RCG':
                y_transport = G_new-self.projection(x_new,G)
                coefficient = max(0.0,np.sum(G_new*y_transport)/np.sum(G*G))
                direction = -G_new+coefficient*self.projection(x_new,direction)
            else:
                direction = -G_new
            q_new = 0.85*q+1
            c = (0.85*q*c+f_new)/q_new
            q = q_new
            result['fval'].append(f_new)
            result['error'].append(np.linalg.norm(G_new))
            result['distance'].append(self.constraint(x_new))
            result['stepsize'].append(eta)
            result['trial_stepsize'].append(trial_eta)
            result['raw_stepsize'].append(raw_eta)
            result['backtracks'].append(j)
            result['time'].append(time.perf_counter()-time0)
            result['iter'] = k+1
            # Ambient differences and alternating BB1/BB2 as in Algorithm 1.
            s, y = x_new-x, G_new-G
            sy, yy = abs(np.sum(s*y)), np.sum(y*y)
            raw_eta = eta0
            if step != 1 and sy > 0 and yy > 0:
                raw_eta = np.sum(s*s)/sy if (k+1)%2 else sy/yy
            x, G = x_new, G_new
        if not result['stop_reason']:
            result['stop_reason'] = 'Maximum iterations reached.'
        result['X'] = x
        result['final_time'] = time.perf_counter()-time0
        return result


class RCG_symplectic(RGD_symplectic):
    name = 'RCG'


class CDF_symplectic(CDL_symplectic):
    def __init__(self,*args,beta=1.0,**kwargs):
        super().__init__(*args,**kwargs)
        self.beta = beta

    def gun(self,X,return_constraint=False):
        JX = Jmul(X)
        Q = X.T@JX
        C = Q-self.J
        field = self.DcalA_adj(X,self.g(self.calA(X,C)),JX,Q)-2*self.beta*(JX@C)
        return (field,C) if return_constraint else field
