"""Display the CPU-time breakdown for 100 CDL and RGD iterations. One figure per initialization."""
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
import time
import numpy as np
from threadpoolctl import threadpool_limits
from Symplectic_Model_Reduction.CDL_symplectic import CDL_symplectic, Jmul
from Symplectic_Model_Reduction.comparison_symplectic import RGD_symplectic
from Symplectic_Model_Reduction.wave_problem import wave_snapshots, initial_basis_and_step
import matplotlib.pyplot as plt

scales = [(200,10), (500,20)]
snapshots = 500
snapshot_budgets = [500, 100]
timing_iterations = 100
timing_tables = []
with threadpool_limits(limits=1, user_api='blas'):
    for n, r in scales:
        full, S, L = wave_snapshots(n, snapshots)
        for init_snapshots in snapshot_budgets:
            case = 'Full' if init_snapshots == snapshots else 'Limited'
            Xinit, obj_fun, obj_gd, gradient_initial, eta = initial_basis_and_step(S, r, init_snapshots)
            gamma = 0.01*gradient_initial
            options = dict(minfeas=5e-4, maxtime=1800, verbosity=0, bb_lower_factor=eta/100,
                           bb_upper_factor=1000*eta)
            riemann_options = dict(options, bb_lower_factor=1e-15, bb_upper_factor=1e5)
            # Separate fixed-work measurement; no convergence tolerance or post-processing.
            for label,method,method_options,eta_start in [
                ('CDL',CDL_symplectic,options,eta),
                ('RGD',RGD_symplectic,riemann_options,1e-3)]:
                fixed_options = dict(method_options,mingradnorm=-1.0,maxiter=timing_iterations)
                model = method((2*n,2*r),obj_fun,obj_gd,gamma,**fixed_options)
                parts = [0.0,0.0]
                original_gun = model.gun
                def timed_gun(X,**kwargs):
                    begin = time.process_time()
                    value = original_gun(X,**kwargs)
                    parts[0] += time.process_time()-begin
                    return value
                model.gun = timed_gun
                if label == 'RGD':
                    original_retraction = model.retraction
                    def timed_retraction(X,H):
                        begin = time.process_time()
                        value = original_retraction(X,H)
                        parts[1] += time.process_time()-begin
                        return value
                    model.retraction = timed_retraction
                start = time.process_time()
                fixed_result = model.solve(eta=eta_start,step=2,line=int(label != 'CDL'),
                                           initial_point=Xinit)
                total_cpu = time.process_time()-start
                if fixed_result['iter'] != timing_iterations:
                    raise RuntimeError((case,n,r,label,fixed_result['stop_reason']))
                parts.append(max(0.0,total_cpu-sum(parts)))
                timing_tables.append((case,n,r,label,*parts,total_cpu))

for case in ['Full','Limited']:
    fig,ax = plt.subplots(figsize=(6,3.8),constrained_layout=True)
    for method,offset in [('CDL',-0.18),('RGD',0.18)]:
        rows = [row for row in timing_tables if row[0] == case and row[3] == method]
        values = np.array([row[4:7] for row in rows])
        bottom = np.zeros(len(rows))
        x = np.arange(len(rows))+offset
        for j,(name,color) in enumerate(zip(
                ['Direction','Retraction','Others'],['#4e79a7','#ed8650','#a3aab5'])):
            ax.bar(x,values[:,j],width=0.32,bottom=bottom,color=color,
                   label=name if method == 'CDL' else None)
            bottom += values[:,j]
        for xpos,height in zip(x,bottom):
            ax.annotate(method,(xpos,height),xytext=(0,3),
                        textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(np.arange(len(scales)),
                  ['('+str(2*n)+', '+str(2*r)+')' for n,r in scales],fontsize=8)
    ax.set_xlabel('Shape of X')
    ax.set_ylabel('CPU time (s)')
    ax.set_title(case+' initialization')
    ax.margins(y=0.22)
    ax.set_axisbelow(True)
    ax.grid(axis='y',linestyle=':',color='#dddddd')
    ax.legend(frameon=False,fontsize=8)


plt.show()
