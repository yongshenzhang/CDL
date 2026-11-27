# -*- coding: utf-8 -*-
"""
CDL method for min f(X), s.t. X^T M X = I.
The functions f and g are supplied by the experiment script.
"""

import time
import numpy as np

from cdl_solver import IterativeSolver


class CDL(IterativeSolver):

    def __init__(self, var_shape, M, f, g, gamma, Lf, minfeas=1e-9,
                 bb_upper_factor=30.0, bb_lower_factor=0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.M = M
        self.f = f
        self.g = g
        self.gamma = gamma
        self.minfeas = minfeas
        self.Lf = Lf
        self.bb_upper_factor = bb_upper_factor
        self.bb_lower_factor = bb_lower_factor
        self.n, self.k = var_shape
        self.Ip = np.eye(self.k)
        self.objective = self.f
        self.constraint = self.constraint_value

    def C(self, X):
        MX = self.M @ X
        return X.T @ MX - self.Ip

    def calA(self, X, CX):
        return X - 0.5 * X @ CX.T

    def constraint_value(self, X):
        CX = self.C(X)
        return np.linalg.norm(CX, 'fro')

    def DcalA(self, X, H):
        MX = self.M @ X
        return 1.5 * H - 0.5 * (H @ (X.T @ MX)
                                + X @ (H.T @ MX) + X @ (MX.T @ H))

    def DcalA_adj(self, X, H):
        MX = self.M @ X
        return H @ (1.5 * self.Ip - 0.5 * X.T @ MX) - 0.5 * MX @ (
            X.T @ H + H.T @ X)

    def gun(self, X, return_constraint=False):
        # D A(X)[D A(X)^*[grad f(A(X))]] + gamma N(X).
        MX = self.M @ X
        QX = X.T @ MX
        CX = QX - self.Ip
        AX = self.calA(X, CX)
        egradf = self.g(AX)
        egradg = egradf @ (self.Ip - 0.5 * CX) - 0.5 * MX @ (
            X.T @ egradf + egradf.T @ X)
        GX = 1.5 * egradg - 0.5 * (egradg @ QX
              + X @ (egradg.T @ MX) + X @ (MX.T @ egradg))
        NX = MX @ (CX.T + CX)
        field = GX + self.gamma * NX
        return (field, CX) if return_constraint else field

    def stepsize(self, step, s, y, k, eta):
        if step == 1:
            return eta

        sy = np.sum(s * y)
        ss = np.sum(s * s)
        yy = np.sum(y * y)
        # Nonpositive or negligible curvature uses the initial step.
        if sy > 1e-12 * np.sqrt(ss * yy):
            if step == 2:
                if k % 2 == 0:
                    eta = sy / yy
                else:
                    eta = ss / sy
            elif step == 3:
                eta = sy / yy
        return max(self.bb_lower_factor / self.Lf,
                   min(eta, self.bb_upper_factor / self.Lf))

    def solve(self, eta=0.02, step=2, line=0, initial_point=None):
        if step != 1:
            eta = max(self.bb_lower_factor / self.Lf,
                      min(eta, self.bb_upper_factor / self.Lf))
        time0 = time.time()
        x = initial_point.copy()
        eta0 = eta
        iter_n = 0
        G, CX = self.gun(x, return_constraint=True)
        error = np.linalg.norm(G, 'fro')
        result = {
            'solver': 'CDL',
            'fval': [self.objective(x)],
            'error': [error],
            'distance': [np.linalg.norm(CX, 'fro')],
            'stepsize': [],
            'time': [time.time() - time0],
            'iter': 0,
            'stop_reason': '',
            'X': x
        }
        running_time = result['time'][-1]

        while True:
            if error <= self._mingradnorm and result['distance'][-1] <= self.minfeas:
                stop_reason = 'Terminated - stationarity and feasibility tolerances reached.'
                break
            if iter_n >= self._maxiter:
                stop_reason = 'Terminated - maximum iterations reached.'
                break
            if running_time >= self._maxtime:
                stop_reason = 'Terminated - maximum time reached.'
                break

            x_new = x - eta * G
            G_new, CX_new = self.gun(x_new, return_constraint=True)
            obj_new = self.objective(x_new)
            dist_new = np.linalg.norm(CX_new, 'fro')
            error = np.linalg.norm(G_new, 'fro')
            iter_n += 1
            running_time = time.time() - time0

            result['fval'].append(obj_new)
            result['error'].append(error)
            result['distance'].append(dist_new)
            result['stepsize'].append(eta)
            result['time'].append(running_time)

            if step != 1:
                s = x_new - x
                y = G_new - G
                eta = self.stepsize(step, s, y, iter_n, eta0)
            x = x_new
            G = G_new

        result['iter'] = iter_n
        result['X'] = x
        result['stop_reason'] = stop_reason
        result['final_time'] = time.time() - time0
        return result
