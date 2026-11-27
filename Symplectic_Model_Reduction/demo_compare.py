"""Refine one CotLift basis and compare objective, feasibility and reduced-model errors."""
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
import time
import numpy as np
from threadpoolctl import threadpool_limits
from Symplectic_Model_Reduction.CDL_symplectic import CDL_symplectic, Jmul
from Symplectic_Model_Reduction.comparison_symplectic import RGD_symplectic, RCG_symplectic
from Symplectic_Model_Reduction.wave_problem import wave_snapshots, initial_basis_and_step
import scipy.linalg as la

n, r = 500, 20
snapshots, init_snapshots = 500, 100   # Use 500 for full-snapshot initialization.
dt = 0.01
absolute_tol, relative_tol, residual_cap = 1e-9, 0.1, 1e-6
minfeas = 5e-4
gamma_factor, bb_upper_multiple = 0.01, 1000
maxiter, maxtime = 30000, 1800

with threadpool_limits(limits=1, user_api='blas'):
    full, S, L = wave_snapshots(n, snapshots, dt=dt)
    Xinit, obj_fun, obj_gd, gradient_initial, eta = initial_basis_and_step(S, r, init_snapshots)
    gamma = gamma_factor*gradient_initial
    options = dict(mingradnorm=absolute_tol,minfeas=minfeas,maxiter=maxiter,
                   maxtime=maxtime,verbosity=0,bb_lower_factor=eta/100,
                   bb_upper_factor=bb_upper_multiple*eta)
    riemann_options = dict(options,bb_lower_factor=1e-15,bb_upper_factor=1e5)

    rows = [('CotLift', Xinit, 0, None)]
    for label, method, settings, eta0 in [
            ('CDL', CDL_symplectic, options, eta), ('RGD', RGD_symplectic, riemann_options, 1e-3),
            ('RCG', RCG_symplectic, riemann_options, 1e-3)]:
        model = method((2*n,2*r), obj_fun, obj_gd, gamma, **settings)
        model._mingradnorm = max(absolute_tol, min(relative_tol*np.linalg.norm(model.gun(Xinit)), residual_cap))
        start = time.process_time()
        result = model.solve(eta=eta0, step=2, line=int(label != 'CDL'), initial_point=Xinit)
        cpu = time.process_time()-start
        basis = result['X']
        rows.append((label, basis, result['iter'], cpu))
        if label == 'CDL':
            start = time.process_time()
            for j in range(20):
                if model.constraint(basis) <= 1e-12:
                    break
                basis = model.calA(basis, model.C(basis))
            rows.append(('CDL-PP', basis, result['iter'], cpu+time.process_time()-start))

    steps = full.shape[1]-1
    energy_full = 0.5*np.sum(full*(L@full), axis=0)
    print('Method       Objective  Iter.    CPU (s)   Feasibility         E_z         E_H')
    for label, basis, iterations, cpu in rows:
        Lr = basis.T@(L@basis)
        Br = Jmul(Lr)
        reduced = np.empty((2*r,steps+1))
        reduced[:,0] = -Jmul(basis.T)@Jmul(full[:,0])
        factor = la.lu_factor(np.eye(2*r)-dt/2*Br)
        right_r = np.eye(2*r)+dt/2*Br
        for k in range(steps):
            reduced[:,k+1] = la.lu_solve(factor,right_r@reduced[:,k])
        reconstructed = basis@reduced
        energy_r = 0.5*np.sum(reduced*(Lr@reduced),axis=0)
        state_error = np.linalg.norm(full-reconstructed)/np.linalg.norm(full)
        energy_error = np.linalg.norm(energy_full-energy_r)/np.linalg.norm(energy_full)
        cpu_text = '--' if cpu is None else '{:.4f}'.format(cpu)
        print('{:<8} {:13.4e} {:5d} {:10} {:12.2e} {:11.2e} {:11.2e}'.format(
            label, obj_fun(basis), iterations, cpu_text, model.constraint(basis), state_error, energy_error))
