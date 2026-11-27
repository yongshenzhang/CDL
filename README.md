# Constraint Dissolving Landing (CDL)

Numerical demos for *A Landing Method Based on Constraint Dissolving for Smooth Optimization with General Orthogonality Constraints*.

The five entry points are ordinary Python scripts. Edit the dimensions, initialization or other parameters at the top of a demo and run the whole file. All problem data are generated locally. No downloads, saved results, LaTeX installation or prior runs are needed.

| Experiment | Script | Output |
| --- | --- | --- |
| Unit sphere | [demo_sphere_flow.py](Sphere_Dynamics/demo_sphere_flow.py) | Five continuous trajectories from initial radii 0.80, 0.85, 1, 1.15 and 1.20. The minimizer is displayed on the first coordinate axis. |
| Indefinite Stiefel | [demo_compare.py](Indefinite_Stiefel_Brockett/demo_compare.py) | One Brockett problem, default `(n,p)=(100,5)`. Prints objective, iterations, CPU time and feasibility for CDL-BB, CDL-BB-PP, RGD, RCG and CDF. |
| Indefinite Stiefel | [demo_geometry.py](Indefinite_Stiefel_Brockett/demo_geometry.py) | Two figures at `(1000,10)`: normalized normal component and coupling with the restoration direction, using identical samples for CDL and CDF. |
| Symplectic model reduction | [demo_compare.py](Symplectic_Model_Reduction/demo_compare.py) | Periodic linear wave, default `(n,r)=(500,20)`. Prints optimization results and relative state and energy errors for CotLift, CDL, CDL-PP, RGD and RCG. Set `init_snapshots` to 100 or 500; the objective always uses all 500 snapshots at the default setting. |
| Symplectic model reduction | [demo_timing.py](Symplectic_Model_Reduction/demo_timing.py) | CPU time for 100 iterations of CDL and RGD, split into direction, retraction and other operations. Full- and limited-snapshot initialization are displayed in separate figures. |

Reported solver times exclude data generation, initialization, curvature estimation and reduced-model evaluation; post-processing time is included for the post-processed methods. CotLift is an initial basis, not an iterative solver.

## Running in Spyder

Download the whole repository (and extract it if downloaded as a ZIP). Open a **demo** in Spyder and press **F5** to run the file. Do not run a selection or copy a single script away from its solver files. You need not change the working directory. Figures appear in the Plots pane with the inline backend, or in a window with an interactive backend. The demos call `plt.show()`; they do not select a backend or save figures.

## Running from a terminal

The tested Windows environment is Anaconda Python 3.12.4, NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.8.4 and threadpoolctl 2.2.0. If these are already installed in your Spyder interpreter, no installation is needed. For a fresh Python 3.12 environment, run the following from the repository root:

```bash
python -m pip install -r requirements.txt
python Sphere_Dynamics/demo_sphere_flow.py
python Indefinite_Stiefel_Brockett/demo_compare.py
python Indefinite_Stiefel_Brockett/demo_geometry.py
python Symplectic_Model_Reduction/demo_compare.py
python Symplectic_Model_Reduction/demo_timing.py
```
