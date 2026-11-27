"""Mixed-sign constraint adapters; retain the existing solver loops."""
import numpy as np
import time
import scipy.linalg as la
from .IST_Brockett_CDL_J import CDL_J
from .IST_Brockett_RGD import RGD
from .IST_Brockett_CDF import CDF


class RGD_J(CDL_J):
    name = 'RGD'
    projection = RGD.projection

    def gun(self, X):
        return self.projection(X, self.g(X))

    def retraction(self, X, H):
        # Economical Cayley formula (27), arXiv:2410.22068v2.
        M = self.J @ X.T @ self.A @ H
        L = H-X@M
        Q = self.Ip-0.5*M+0.25*self.J@L.T@self.A@L
        try:
            return -X+la.solve(Q.T,(L+2*X).T).T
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


class RCG_J(RGD_J):
    name = 'RCG'


class CDF_J(CDL_J):
    solve = CDL_J.solve
    fun = CDF.fun

    def __init__(self, *args, beta=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta

    def gun(self, X):
        AX = self.A @ X
        Q = X.T @ AX
        C = Q-self.J
        return self.DcalA_adj(X, self.g(self.calA(X, C)), AX, Q) + (2*self.beta)*(AX @ C)
