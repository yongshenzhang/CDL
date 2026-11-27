"""Normal components and restoration coupling at identical sample points."""
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from Indefinite_Stiefel_Brockett.IST_Brockett_CDL_J import CDL_J

n, p = 1000, 10
m, q = 3*n//4, 3*p//5
seed = 2
nsample = 10
delta = np.logspace(-7, -2, 31)
rng = np.random.default_rng(seed)

with threadpool_limits(limits=1, user_api="blas"):
    index = np.arange(1, n+1, dtype=float)
    B = np.minimum.outer(index, index)/np.maximum.outer(index, index)
    B /= la.eigh(B, eigvals_only=True, subset_by_index=[n-1, n-1])[0]
    d = np.r_[np.arange(1, m+1, dtype=float),
              -np.arange(n-m, 0, -1, dtype=float)]
    A = np.diag(d)
    D = np.diag(np.arange(p, 0, -1, dtype=float)/p)
    J = np.diag(np.r_[np.ones(q), -np.ones(p-q)])

    def obj_fun(X):
        return 0.5*np.sum(X*(B@X@D))

    def obj_gd(X):
        return B@X@D

    helper = CDL_J((n, p), A, J, obj_fun, obj_gd, 0.0, 1.0, verbosity=0)
    values = np.zeros((nsample, len(delta), 5))

    for sample in range(nsample):
        Z, _ = np.linalg.qr(rng.standard_normal((m, q)))
        W, _ = np.linalg.qr(rng.standard_normal((n-m, p-q)))
        Xinit = np.zeros((n, p))
        Xinit[:m, :q] = Z/np.sqrt(d[:m])[:, None]
        Xinit[m:, q:] = W/np.sqrt(-d[m:])[:, None]
        AX = A@Xinit
        T = rng.standard_normal((p, p))
        T = 0.5*(T+T.T)
        Z = AX@T
        Z /= np.linalg.norm(Z, 'fro')
        for j, amplitude in enumerate(delta):
            X = Xinit+amplitude*np.linalg.norm(Xinit, 'fro')*Z
            AX = A@X
            Q = X.T@AX
            CX = Q-J
            U = helper.DcalA_adj(X, obj_gd(helper.calA(X, CX)), AX, Q)
            G = helper.DcalA(X, U, AX, Q)
            N = 2*AX@CX
            denominator = np.linalg.norm(U, 'fro')
            H = AX.T@AX
            H = 0.5*(H+H.T)
            normal = []
            # The Lyapunov solve is a diagnostic, not part of the CDL iteration.
            for direction in [U, G]:
                R = AX.T@direction+direction.T@AX
                S = la.solve_continuous_lyapunov(H, R)
                S = 0.5*(S+S.T)
                PN = AX@S
                normal.append(np.linalg.norm(PN, 'fro')/denominator)
            values[sample, j] = [np.linalg.norm(CX, 'fro'), *normal,
                                abs(np.sum(U*N))/denominator,
                                abs(np.sum(G*N))/denominator]

    # Common measured-violation grid; interpolation is only for the median curves.
    cmin = np.max(values[:, 0, 0])
    cmax = np.min(values[:, -1, 0])
    constraint = np.logspace(np.log10(cmin), np.log10(cmax), 100)
    interpolated = np.empty((nsample, len(constraint), 4))
    for sample in range(nsample):
        for j in range(4):
            interpolated[sample, :, j] = 10**np.interp(
                np.log10(constraint), np.log10(values[sample, :, 0]),
                np.log10(values[sample, :, j+1]))
    median = np.median(interpolated, axis=0)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
    'text.usetex': False, 'font.size': 10, 'axes.labelsize': 11,
    'legend.fontsize': 9, 'axes.spines.right': False,
    'axes.spines.top': False, 'axes.linewidth': 0.8, 'ps.fonttype': 3})
ylabels = [
    r'$\Vert P_{{\rm N}_X\mathcal{L}_X}d(X)\Vert/\Vert U(X)\Vert$',
    r'$|\langle d(X),N(X)\rangle|/\Vert U(X)\Vert$']
for panel in range(2):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for sample in range(nsample):
        for method, color in enumerate(['#BED5E8', '#F0BABA']):
            ax.loglog(values[sample, :, 0], values[sample, :, 1+2*panel+method],
                      color=color, linewidth=0.65, zorder=1)
    for method, (label, color) in enumerate([(r'CDF ($d=U$)', '#4477AA'),
                                            (r'CDL ($d=G$)', '#D62728')]):
        ax.loglog(constraint, median[:, 2*panel+method], color=color,
                  linewidth=2.0, label=label, zorder=3)
    ax.set_xlabel(r'$\Vert C(X)\Vert$')
    ax.set_ylabel(ylabels[panel], fontsize=12)
    ax.grid(axis='y', which='major', linestyle='--', linewidth=0.5, color='#DDDDDD')
    ax.legend(frameon=False, loc='best')
    fig.tight_layout()
plt.show()
