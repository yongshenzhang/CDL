"""Periodic linear wave, CotLift initialization and initial merit curvature."""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu, LinearOperator, eigsh
from .CDL_symplectic import CDL_symplectic, Jmul, mulJ


def wave_snapshots(n, snapshots=500, c=0.1, T=50.0, dt=0.01):
    h = 1/n
    grid = np.arange(n)*h
    Dxx = sp.diags([np.ones(n-1),-2*np.ones(n),np.ones(n-1)],[-1,0,1],format='lil')
    Dxx[0,-1] = Dxx[-1,0] = 1
    K = (-c*c/(h*h)*Dxx).tocsc()
    L = sp.block_diag((K,sp.eye(n)),format='csc')
    B = sp.bmat([[None,sp.eye(n)],[-K,None]],format='csc')

    zeta = 10*np.abs(grid-0.5)
    q0 = np.zeros(n)
    mask = zeta <= 1
    q0[mask] = 1-1.5*zeta[mask]**2+0.75*zeta[mask]**3
    mask = (zeta > 1) & (zeta <= 2)
    q0[mask] = 0.25*(2-zeta[mask])**3
    z0 = np.r_[q0,np.zeros(n)]
    steps = int(round(T/dt))
    full = np.empty((2*n,steps+1))
    full[:,0] = z0
    left = splu(sp.eye(2*n,format='csc')-dt/2*B)
    right = sp.eye(2*n,format='csc')+dt/2*B
    for k in range(steps):
        full[:,k+1] = left.solve(right@full[:,k])
    indices = np.linspace(0,steps,snapshots,dtype=int)
    S = full[:,indices]
    return full, S, L


def initial_basis_and_step(S, r, init_snapshots):
    n, snapshots = S.shape[0]//2, S.shape[1]
    JS = Jmul(S)
    scale = np.sum(S*S)
    init_indices = np.linspace(0,snapshots-1,init_snapshots,dtype=int)
    Sinit = S[:,init_indices]
    U,_,_ = la.svd(np.concatenate((Sinit[:n],Sinit[n:]),axis=1),
                   full_matrices=False)
    Xinit = la.block_diag(U[:,:r],U[:,:r])
    def obj_fun(X):
        coordinates = -Jmul(X.T)@JS
        residual = S-X@coordinates
        return 0.5*np.sum(residual*residual)/scale

    def obj_gd(X):
        coordinates = -Jmul(X.T)@JS
        residual = S-X@coordinates
        return (-residual@coordinates.T+JS@(residual.T@mulJ(X)))/scale
    gradient_initial = np.linalg.norm(obj_gd(Xinit))
    curvature_beta = 0.1*gradient_initial
    helper = CDL_symplectic((2*n,2*r),obj_fun,obj_gd,curvature_beta)
    Jr = helper.J
    JX = Jmul(Xinit)
    QX = Xinit.T@JX
    CX = QX-Jr
    AX = helper.calA(Xinit,CX)
    E = obj_gd(AX)

    def obj_hess(X,H):
        coordinates = -Jmul(X.T)@JS
        dcoordinates = -Jmul(H.T)@JS
        residual = S-X@coordinates
        dresidual = -H@coordinates-X@dcoordinates
        return (-dresidual@coordinates.T-residual@dcoordinates.T
                +JS@(dresidual.T@mulJ(X))+JS@(residual.T@mulJ(H)))/scale

    def merit_hess_vec(v):
        H = v.reshape(2*n,2*r)
        JH = Jmul(H)
        dQ = H.T@JX+Xinit.T@JH
        value = helper.DcalA_adj(Xinit,obj_hess(AX,helper.DcalA(Xinit,H,JX,QX)),JX,QX)
        value += 0.5*E@mulJ(dQ)
        value += 0.5*JH@(E.T@mulJ(Xinit)+Jmul(Xinit.T)@E)
        value += 0.5*JX@(E.T@mulJ(H)+Jmul(H.T)@E)
        value -= 2*curvature_beta*(JH@CX+JX@dQ)
        return value.ravel()

    operator = LinearOperator((4*n*r,4*n*r),matvec=merit_hess_vec,dtype=float)
    LH = 2*abs(eigsh(operator,k=1,which='LM',tol=1e-8,
                    v0=np.random.default_rng(19).standard_normal(4*n*r),
                    return_eigenvectors=False)[0])
    eta = 1/LH

    return Xinit, obj_fun, obj_gd, gradient_initial, eta
