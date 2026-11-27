"""Gradient method for f(A(X)) + beta/2 ||C(X)||_F^2."""
import time
import numpy as np
from .IST_Brockett_CDL import CDL


class CDF(CDL):
    def __init__(self, *args, beta=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta

    def fun(self, X):
        C = self.C(X)
        return self.f(self.calA(X, C)) + 0.5*self.beta*np.sum(C*C)

    def gun(self, X):
        C = self.C(X)
        return self.DcalA_adj(X, self.g(self.calA(X, C))) + 2*self.beta*self.M @ X @ C

    def solve(self, eta=0.02, step=2, line=1, initial_point=None):
        if line != 1 or step not in (1, 2, 3) or eta <= 0:
            raise ValueError('Use line=1, step in (1,2,3), and eta>0.')
        if self.beta <= 0:
            raise ValueError('beta must be positive.')
        time0 = time.perf_counter()
        x = initial_point.copy()
        G = self.gun(x)
        h = self.fun(x)
        eta0 = eta
        result = {'solver': 'CDF', 'fval': [self.f(x)], 'hval': [h],
                  'error': [np.linalg.norm(G)], 'distance': [self.constraint(x)],
                  'stepsize': [], 'time': [time.perf_counter()-time0],
                  'iter': 0, 'X': x, 'stop_reason': ''}
        for k in range(self._maxiter):
            if result['error'][-1] <= self._mingradnorm and result['distance'][-1] <= self.minfeas:
                result['stop_reason'] = 'Stationarity and feasibility tolerances reached.'
                break
            if time.perf_counter()-time0 >= self._maxtime:
                result['stop_reason'] = 'Maximum time reached.'
                break
            accepted = False
            for j in range(50):
                x_new = x - eta*G
                h_new = self.fun(x_new)
                if h_new <= h - 1e-4*eta*np.sum(G*G):
                    accepted = True
                    break
                eta *= 0.5
            if not accepted:
                result['stop_reason'] = 'Line search failed.'
                break
            G_new = self.gun(x_new)
            result['fval'].append(self.f(x_new))
            result['hval'].append(h_new)
            result['error'].append(np.linalg.norm(G_new))
            result['distance'].append(self.constraint(x_new))
            result['stepsize'].append(eta)
            result['time'].append(time.perf_counter()-time0)
            result['iter'] = k+1
            if step != 1:
                eta = self.stepsize(step, x_new-x, G_new-G, k+1, eta0)
            else:
                eta = eta0
            x, G, h = x_new, G_new, h_new
        if not result['stop_reason']:
            result['stop_reason'] = 'Maximum iterations reached.'
        result['X'] = x
        result['final_time'] = time.perf_counter()-time0
        return result
