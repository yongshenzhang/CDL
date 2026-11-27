"""Compare CDL, CDL with post-processing, RGD, RCG and CDF on one Brockett problem.

Change n, p and seed below. Times exclude problem setup and initial curvature estimation.
"""
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
import time
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import LinearOperator, eigsh
from threadpoolctl import threadpool_limits
from Indefinite_Stiefel_Brockett.IST_Brockett_CDL_J import CDL_J
from Indefinite_Stiefel_Brockett.IST_comparison_J import RGD_J, RCG_J, CDF_J


n, p = 100, 5
m, q = 3*n//4, 3*p//5
seed = 1
mingradnorm, minfeas = 1e-5, 1e-4
maxiter, maxtime = 100000, 1800

with threadpool_limits(limits=1, user_api="blas"):
    rng = np.random.default_rng(seed)
    index = np.arange(1,n+1,dtype=float)
    B = np.minimum.outer(index,index)/np.maximum.outer(index,index)
    B /= la.eigh(B,eigvals_only=True,subset_by_index=[n-1,n-1])[0]
    d = np.r_[np.arange(1,m+1,dtype=float),-np.arange(n-m,0,-1,dtype=float)]
    A = np.diag(d)
    D = np.diag(np.arange(p,0,-1,dtype=float)/p)
    J = np.diag(np.r_[np.ones(q),-np.ones(p-q)])
    Z,_ = np.linalg.qr(rng.standard_normal((m,q)))
    W,_ = np.linalg.qr(rng.standard_normal((n-m,p-q)))
    Xinit = np.zeros((n,p))
    Xinit[:m,:q] = Z/np.sqrt(d[:m])[:,None]
    Xinit[m:,q:] = W/np.sqrt(-d[m:])[:,None]

    def obj_fun(X):
        return 0.5*np.sum(X*(B@X@D))

    def obj_gd(X):
        return B@X@D

    gamma = 0.01*np.linalg.norm(obj_gd(Xinit))
    beta = 0.1*np.linalg.norm(obj_gd(Xinit))
    curvature_beta = beta
    helper = CDL_J((n,p),A,J,obj_fun,obj_gd,gamma,1.0,verbosity=0)
    MX = A@Xinit
    CX = helper.C(Xinit)
    E = obj_gd(helper.calA(Xinit,CX))

    def hess_vec(v):
        H = v.reshape(n,p)
        MH = A@H
        DC = H.T@MX+MX.T@H
        value = helper.DcalA_adj(Xinit,obj_gd(helper.DcalA(Xinit,H)))
        value -= 0.5*E@DC@J
        value -= 0.5*MH@(J@Xinit.T@E+E.T@Xinit@J)
        value -= 0.5*MX@(J@H.T@E+E.T@H@J)
        value += 2*curvature_beta*(MH@CX+MX@DC)
        return value.ravel()

    operator = LinearOperator((n*p,n*p),matvec=hess_vec,dtype=float)
    LH = 2*abs(eigsh(operator,k=1,which='LM',tol=1e-8,
                    v0=np.random.default_rng(19).standard_normal(n*p),
                    return_eigenvectors=False)[0])
    eta = 1/LH
    options = dict(minfeas=minfeas, mingradnorm=mingradnorm, maxiter=maxiter,
                   maxtime=maxtime, verbosity=0, bb_lower_factor=eta/100,
                   bb_upper_factor=np.inf)
    riemann_options = dict(options, bb_lower_factor=1e-15, bb_upper_factor=1e5)
    print("Method          Objective   Iter.    CPU (s)   Feasibility")
    for label, method, settings, eta0 in [
            ('CDL-BB', CDL_J, options, eta), ('RGD', RGD_J, riemann_options, 1e-3),
            ('RCG', RCG_J, riemann_options, 1e-3), ('CDF', CDF_J, dict(options, beta=beta), eta)]:
        model = method((n,p), A, J, obj_fun, obj_gd, gamma, 1.0, **settings)
        start = time.process_time()
        result = model.solve(eta=eta0, step=2, line=int(label in ('RGD','RCG')),
                             initial_point=Xinit)
        X = result['X'].copy()
        if label == 'CDF':
            for j in range(2):
                X = model.calA(X, model.C(X))
        cpu = time.process_time()-start
        fmt = '{:<12} {:12.4e} {:6d} {:10.4f} {:13.2e}'
        print(fmt.format(label, obj_fun(X), result['iter'], cpu, model.constraint(X)))
        if label == 'CDL-BB':
            start = time.process_time()
            for j in range(20):
                if model.constraint(X) <= 1e-12:
                    break
                X = model.calA(X, model.C(X))
            cpu += time.process_time()-start
            print(fmt.format('CDL-BB-PP', obj_fun(X), result['iter'], cpu, model.constraint(X)))
