"""
Precision Stage Control Demo
==============================
Runs a step-response comparison: open-loop vs PID vs LQR, then computes
the positioning error budget.

Usage:
    python notebooks/stage_control_demo.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import solve_discrete_are

from src.model.stage import StageParams, stage_ss, stage_ss_2dof, discretise, natural_frequency, damping_ratio
from src.controller.pid import DiscretePID, PIDParams, tune_manual
from src.analysis.error_budget import compute_error_budget, print_error_budget, plot_error_budget_waterfall


def main():
    # ─── Parameters ────────────────────────────────────────────────────────────
    params = StageParams()
    dt = 1e-4    # 10 kHz control loop (typical for high-precision stages)
    T_sim = 0.1  # seconds
    n_steps = int(T_sim / dt)
    t = np.arange(n_steps) * dt * 1000  # in ms

    omega_n = natural_frequency(params)
    zeta    = damping_ratio(params)
    print(f"Stage parameters:")
    print(f"  Natural frequency: {omega_n/(2*np.pi):.1f} Hz ({omega_n:.1f} rad/s)")
    print(f"  Damping ratio:     {zeta:.3f}")
    print(f"  Bandwidth est.:    {omega_n/(2*np.pi)*0.7:.1f} Hz (open-loop)\n")

    A, B, C, D = stage_ss(params)
    Phi, Gamma = discretise(A, B, dt, method='zoh')

    # ─── Step reference ────────────────────────────────────────────────────────
    r = np.zeros(n_steps)
    r[n_steps // 10:] = 1e-6   # 1 µm step at t = T_sim/10

    rng = np.random.default_rng(0)

    # ─── 1. Open-loop (zero input, just initial velocity kick for visualisation) ─
    x = np.array([0.0, 0.0])
    pos_ol = np.zeros(n_steps)
    for k in range(n_steps):
        u = 0.0
        x = Phi @ x + Gamma.flatten() * u
        pos_ol[k] = float(C @ x)

    # ─── 2. PID control ────────────────────────────────────────────────────────
    omega_c_pid = 2 * np.pi * 200   # 200 Hz bandwidth target
    pid_params = tune_manual(omega_c_pid, params.m, params.c, params.k)
    pid = DiscretePID(params=pid_params, dt=dt)

    x = np.array([0.0, 0.0])
    pos_pid = np.zeros(n_steps)
    u_pid_arr = np.zeros(n_steps)
    for k in range(n_steps):
        y_meas = float(C @ x) + rng.normal(0, params.sensor_noise_std)
        u = pid.compute(r=r[k], y=y_meas)
        x = Phi @ x + Gamma.flatten() * u
        pos_pid[k] = float(C @ x)
        u_pid_arr[k] = u

    # ─── 3. LQR (optimal state feedback) ───────────────────────────────────────
    Q_lqr = np.diag([1e12, 1e4])   # penalise position heavily, velocity lightly
    R_lqr = np.array([[1.0]])
    try:
        P_lqr = solve_discrete_are(Phi, Gamma, Q_lqr, R_lqr)
        K_lqr = np.linalg.inv(R_lqr + Gamma.T @ P_lqr @ Gamma) @ Gamma.T @ P_lqr @ Phi
    except Exception:
        K_lqr = np.array([[pid_params.Kp, pid_params.Kd]])  # fallback

    x = np.array([0.0, 0.0])
    pos_lqr = np.zeros(n_steps)
    u_lqr_arr = np.zeros(n_steps)
    for k in range(n_steps):
        ref_state = np.array([r[k], 0.0])
        u = float(-K_lqr @ (x - ref_state))
        u = np.clip(u, params.u_min, params.u_max)
        x = Phi @ x + Gamma.flatten() * u
        pos_lqr[k] = float(C @ x)
        u_lqr_arr[k] = u

    # ─── Metrics ───────────────────────────────────────────────────────────────
    step_start = n_steps // 10
    settle_band = 0.02 * 1e-6   # 2% of step size

    def settling_time(pos, ref, start_idx):
        for i in range(start_idx, len(pos) - 1):
            if np.all(np.abs(pos[i:] - ref[start_idx]) < settle_band):
                return (i - start_idx) * dt * 1000  # ms
        return float('inf')

    def overshoot(pos, ref, start_idx):
        step = ref[start_idx]
        if step == 0:
            return 0
        peak = np.max(pos[start_idx:]) - step
        return 100 * peak / step

    print("Step Response Performance:")
    print(f"  PID — Settling time: {settling_time(pos_pid, r, step_start):.2f} ms  |  Overshoot: {overshoot(pos_pid, r, step_start):.1f}%")
    print(f"  LQR — Settling time: {settling_time(pos_lqr, r, step_start):.2f} ms  |  Overshoot: {overshoot(pos_lqr, r, step_start):.1f}%\n")

    # ─── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 8))
    fig.suptitle("Precision Stage — Controller Comparison", fontsize=13, fontweight='bold')
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

    # Step response
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(t, r * 1e6, 'k:', linewidth=1.0, label='Reference (1 µm step)')
    ax1.plot(t, pos_pid * 1e6, 'steelblue', linewidth=1.2, label='PID')
    ax1.plot(t, pos_lqr * 1e6, 'darkorange', linewidth=1.2, label='LQR')
    ax1.set_ylabel('Position [µm]')
    ax1.set_xlabel('Time [ms]')
    ax1.set_title('Step Response Comparison (1 µm step input)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, T_sim * 1000])

    # PID control input
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(t, u_pid_arr, 'steelblue', linewidth=0.8)
    ax2.set_ylabel('Force [N]')
    ax2.set_xlabel('Time [ms]')
    ax2.set_title('PID Control Effort')
    ax2.grid(True, alpha=0.3)

    # LQR control input
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(t, u_lqr_arr, 'darkorange', linewidth=0.8)
    ax3.set_ylabel('Force [N]')
    ax3.set_xlabel('Time [ms]')
    ax3.set_title('LQR Control Effort')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # ─── Error budget ──────────────────────────────────────────────────────────
    print("\nComputing error budget (this takes a few seconds)...")
    budget = compute_error_budget(params, controller_bandwidth_hz=200.0, dt=dt)
    print_error_budget(budget)
    plot_error_budget_waterfall(budget)


if __name__ == "__main__":
    main()
