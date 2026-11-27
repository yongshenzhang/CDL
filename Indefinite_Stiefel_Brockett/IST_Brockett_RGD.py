"""Euclidean-metric RGD and transported PR+ RCG on X.T M X=I."""
import time
import numpy as np
import scipy.linalg as sla
from .IST_Brockett_CDL import CDL


class RGD(CDL):
    name = 'RGD'

    def projection(self, X, H):
        MX = self.M @ X
        B = MX.T @ MX
        S = sla.solve_sylvester(B, B, MX.T @ H + H.T @ MX)
        return H - MX @ S

    def gun(self, X):
        return self.projection(X, self.g(X))

    def retraction(self, X, H):
        Y = X + H
        Q = Y.T @ self.M @ Y
        d, U = sla.eigh(0.5*(Q+Q.T))
        if d[0] <= 0:
            return None
        return Y @ ((U / np.sqrt(d)) @ U.T)

    def solve(self, eta=0.02, step=2, line=1, initial_point=None):
        time0 = time.perf_counter()
        x = initial_point.copy()
        G = self.gun(x)
        direction = -G
        eta0 = eta
        result = {'solver': self.name, 'fval': [self.f(x)],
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
            slope = np.sum(G*direction)
            if self.name == 'RCG' and slope >= -1e-3*np.sum(G*G):
                direction = -G
                slope = -np.sum(G*G)
            # Backtrack until the retraction is defined and Armijo holds.
            accepted = False
            for j in range(50):
                x_new = self.retraction(x, eta*direction)
                if x_new is not None:
                    f_new = self.f(x_new)
                    if f_new <= result['fval'][-1] + 1e-4*eta*slope:
                        accepted = True
                        break
                eta *= 0.5
            if not accepted:
                result['stop_reason'] = 'Line search failed.'
                break
            G_new = self.gun(x_new)
            if step != 1 or self.name == 'RCG':
                y = G_new - self.projection(x_new, G)
            if self.name == 'RCG':
                coefficient = max(0.0, np.sum(G_new*y)/np.sum(G*G))
                direction = -G_new + coefficient*self.projection(x_new, direction)
            else:
                direction = -G_new
            result['fval'].append(f_new)
            result['error'].append(np.linalg.norm(G_new))
            result['distance'].append(self.constraint(x_new))
            result['stepsize'].append(eta)
            result['time'].append(time.perf_counter()-time0)
            result['iter'] = k+1
            if step != 1:
                s = self.projection(x_new, x_new-x)
                eta = self.stepsize(step, s, y, k+1, eta0)
            else:
                eta = eta0
            x, G = x_new, G_new
        if not result['stop_reason']:
            result['stop_reason'] = 'Maximum iterations reached.'
        result['X'] = x
        result['final_time'] = time.perf_counter()-time0
        return result


class RCG(RGD):
    name = 'RCG'
