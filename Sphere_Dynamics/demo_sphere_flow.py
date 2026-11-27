# -*- coding: utf-8 -*-
"""Continuous CDL trajectories on the unit sphere in R^3.

min f(x)=1-x[0], subject to x.T@x=1. The unique minimizer is (1,0,0).
Numerically integrate the ambient ODE without projection or normalization.
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


gamma = 1.0
t_end = 12.0
radii = [0.8, 0.85, 1.0, 1.15, 1.2]
azimuths = np.deg2rad([105.0, -50.0, 155.0, 65.0, -85.0])
polar_angle = np.deg2rad(70.0)
rtol = 1e-10
atol = 1e-12
target = np.array([1.0, 0.0, 0.0])
t_eval = np.linspace(0.0, t_end, 1201)


def landing_system(t, x):
    C = np.dot(x, x) - 1.0
    DA = (1.0 - 0.5*C)*np.eye(3) - np.outer(x, x)
    # grad f(A(x))=-target; DA is self-adjoint for the sphere.
    return DA @ DA @ target - 2.0*gamma*C*x


plot_labels = [r'$X_{\mathrm{inside}}^{1}$', r'$X_{\mathrm{inside}}^{2}$',
               r'$X_{\mathrm{on}}$', r'$X_{\mathrm{outside}}^{1}$',
               r'$X_{\mathrm{outside}}^{2}$']
colors = ['#4477AA', '#66AABB', '#228833', '#CC3311', '#AA4499']
solutions = []
initial_points = []
for j, radius in enumerate(radii):
    phi = azimuths[j]
    direction = np.array([np.cos(polar_angle), np.sin(polar_angle)*np.cos(phi),
                          np.sin(polar_angle)*np.sin(phi)])
    x0 = radius * direction
    result = solve_ivp(landing_system, (0.0, t_end), x0, method='DOP853',
                       t_eval=t_eval, rtol=rtol, atol=atol)
    if not result.success:
        raise RuntimeError(result.message)
    x = result.y.T
    solutions.append(x)
    initial_points.append(x0)

# Figure: only continuous trajectories and their known common minimizer.
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
fig = plt.figure(figsize=(7.2, 4.8))
ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
u, v = np.meshgrid(np.linspace(0, 2*np.pi, 65), np.linspace(0, np.pi, 33))
sx, sy, sz = np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)
ax.plot_wireframe(sx, sy, sz, rstride=4, cstride=8, color='#d5d9dd',
                  linewidth=0.5, zorder=1)
for j, x in enumerate(solutions):
    ax.plot(x[:, 0], x[:, 1], x[:, 2], color=colors[j], lw=2.1,
            label=plot_labels[j], zorder=3)
    x0 = initial_points[j]
    ax.scatter(*x0, color=colors[j], s=36, marker='o', depthshade=False, zorder=4)
    # Arrow locations are actual trajectory points; vectors are displayed only.
    for index in [3, 60]:
        delta = x[index+5]-x[index]
        delta = 0.10*delta/np.linalg.norm(delta)
        ax.quiver(*x[index], *delta, color=colors[j], linewidth=1.4,
                   arrow_length_ratio=0.45, zorder=5)
ax.scatter(*target, color='black', marker='*', s=120, depthshade=False, zorder=6)
ax.text(1.08, 0.0, 0.10, r'$x^\star$', fontsize=12)
ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), zlim=(-1.15, 1.25),
       xlabel=r'$x_1$', ylabel=r'$x_2$', zlabel=r'$x_3$')
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=18, azim=-65)
ax.set_xticks([-1, 0, 1])
ax.set_yticks([-1, 0, 1])
ax.set_zticks([-1, 0, 1])
fig.legend(*ax.get_legend_handles_labels(), loc='center left',
           bbox_to_anchor=(0.78, 0.55), frameon=False, fontsize=10)
ax.grid(False)
for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
    axis.pane.fill = False
    axis.pane.set_edgecolor('#eeeeee')
    axis.pane.set_alpha(1.0)
fig.subplots_adjust(left=0.02, right=0.73, bottom=0.06, top=0.98)
plt.show()
