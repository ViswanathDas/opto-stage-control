"""
Precision Stage Control Demo — Full Benchmark
==============================================
Runs a complete controller comparison and characterisation pipeline:

  Part 1 — Stage parameters display
  Part 2 — Step response: PID vs LQR vs MPC  (controller comparison)
  Part 3 — Constrained MPC benchmark  (tight actuator limits, MPC advantage)
  Part 4 — FRF identification  (chirp excitation → parametric model fit)
  Part 5 — Positioning error budget  (noise + vibration + thermal analysis)

Usage:
    pip install -r requirements.txt
    python notebooks/stage_control_demo.py

Plots are saved to: plots/  (auto-created)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ── FAST_MODE ──────────────────────────────────────────────────────────────────
# Set FAST_MODE = True for a quick (~30 second) run with reduced MPC steps.
# Set FAST_MODE = False for full-quality plots (recommended on your own machine).
FAST_MODE = False

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — swap to TkAgg / Qt5Agg for live viewing
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import solve_discrete_are

from src.model.stage import (
    StageParams, stage_ss, stage_ss_2dof, discretise,
    natural_frequency, damping_ratio,
)
from src.controller.pid import DiscretePID, PIDParams, tune_manual
from src.controller.mpc import StageMPC, MPCParams
from src.analysis.error_budget import (
    compute_error_budget, print_error_budget, plot_error_budget_waterfall,
)
from src.identification.frf import (
    chirp_signal, compute_frf, fit_mass_spring_damper, plot_frf,
)

# ── Output folder ──────────────────────────────────────────────────────────────
PLOT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  → saved: plots/{name}")


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Stage parameters
# ══════════════════════════════════════════════════════════════════════════════
def part1_parameters():
    print("=" * 60)
    print("PART 1 — Stage Parameters")
    print("=" * 60)
    params = StageParams()
    omega_n = natural_frequency(params)
    zeta    = damping_ratio(params)
    print(f"  Mass:                 {params.m:.1f} kg")
    print(f"  Stiffness:            {params.k:.0f} N/m")
    print(f"  Damping:              {params.c:.0f} N·s/m")
    print(f"  Natural frequency:    {omega_n/(2*np.pi):.1f} Hz  ({omega_n:.1f} rad/s)")
    print(f"  Damping ratio ζ:      {zeta:.4f}  (underdamped)")
    print(f"  Encoder resolution:   {params.encoder_res*1e9:.0f} nm")
    print(f"  Sensor noise σ:       {params.sensor_noise_std*1e9:.0f} nm")
    print(f"  Actuator limits:      ±{params.u_max:.0f} N")
    print()
    return params


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Step response: PID vs LQR vs MPC
# ══════════════════════════════════════════════════════════════════════════════
def part2_controller_comparison(params):
    print("=" * 60)
    print("PART 2 — Controller Comparison (PID / LQR / MPC)")
    print("=" * 60)

    dt       = 1e-4       # 10 kHz control loop
    T_sim    = 0.15       # seconds
    n_steps  = int(T_sim / dt)
    t_ms     = np.arange(n_steps) * dt * 1000

    A, B, C, D = stage_ss(params)
    Phi, Gamma = discretise(A, B, dt, method='zoh')

    step_size = 1e-6      # 1 µm step
    r = np.zeros(n_steps)
    step_idx = n_steps // 10
    r[step_idx:] = step_size

    rng = np.random.default_rng(0)

    # ── PID ──────────────────────────────────────────────────────────────────
    omega_c = 2 * np.pi * 200
    pid_p   = tune_manual(omega_c, params.m, params.c, params.k)
    pid     = DiscretePID(params=pid_p, dt=dt)

    x = np.zeros(2)
    pos_pid, u_pid = np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        y = (C @ x).item() + rng.normal(0, params.sensor_noise_std)
        u = pid.compute(r=r[k], y=y)
        x = Phi @ x + Gamma.flatten() * u
        pos_pid[k] = (C @ x).item()
        u_pid[k]   = u

    # ── LQR ──────────────────────────────────────────────────────────────────
    Q_lqr = np.diag([1e12, 1e4])
    R_lqr = np.array([[1.0]])
    P_lqr = solve_discrete_are(Phi, Gamma, Q_lqr, R_lqr)
    K_lqr = np.linalg.inv(R_lqr + Gamma.T @ P_lqr @ Gamma) @ Gamma.T @ P_lqr @ Phi

    x = np.zeros(2)
    pos_lqr, u_lqr = np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        u = float(-K_lqr @ (x - np.array([r[k], 0.0])))
        u = np.clip(u, params.u_min, params.u_max)
        x = Phi @ x + Gamma.flatten() * u
        pos_lqr[k] = (C @ x).item()
        u_lqr[k]   = u

    # ── MPC ──────────────────────────────────────────────────────────────────
    mpc_p = MPCParams(N=20, Q_pos=1e10, Q_vel=1e4, R_u=1.0, R_du=0.1,
                      u_min=params.u_min, u_max=params.u_max)
    mpc = StageMPC(Phi, Gamma, C, mpc_p)

    x = np.zeros(2)
    pos_mpc, u_mpc = np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        u = mpc.compute(x, r[k])
        x = Phi @ x + Gamma.flatten() * u
        pos_mpc[k] = (C @ x).item()
        u_mpc[k]   = u

    # ── Metrics ───────────────────────────────────────────────────────────────
    settle_band = 0.02 * step_size   # 2% band

    def settling_time_ms(pos, start):
        for i in range(start, len(pos) - 1):
            if np.all(np.abs(pos[i:] - step_size) < settle_band):
                return (i - start) * dt * 1000
        return float('inf')

    def overshoot_pct(pos, start):
        peak = np.max(pos[start:]) - step_size
        return 100 * peak / step_size

    st_pid  = settling_time_ms(pos_pid,  step_idx)
    st_lqr  = settling_time_ms(pos_lqr,  step_idx)
    st_mpc  = settling_time_ms(pos_mpc,  step_idx)
    os_pid  = overshoot_pct(pos_pid,  step_idx)
    os_lqr  = overshoot_pct(pos_lqr,  step_idx)
    os_mpc  = overshoot_pct(pos_mpc,  step_idx)

    print(f"\n  Controller  | Settling time | Overshoot | Peak force")
    print(f"  ------------|---------------|-----------|----------")
    print(f"  PID         | {st_pid:>8.2f} ms  | {os_pid:>6.1f} %  | {np.max(np.abs(u_pid)):>6.1f} N")
    print(f"  LQR         | {st_lqr:>8.2f} ms  | {os_lqr:>6.1f} %  | {np.max(np.abs(u_lqr)):>6.1f} N")
    print(f"  MPC         | {st_mpc:>8.2f} ms  | {os_mpc:>6.1f} %  | {np.max(np.abs(u_mpc)):>6.1f} N")
    print()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("Precision Stage — PID vs LQR vs MPC (1 µm step, ±50 N actuator)",
                 fontsize=12, fontweight='bold')
    gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35)

    ax_pos = fig.add_subplot(gs[0, :])
    ax_pos.plot(t_ms, r * 1e6, 'k:', lw=1.0, label='Reference 1 µm')
    ax_pos.plot(t_ms, pos_pid * 1e6, color='steelblue',  lw=1.2, label=f'PID  ({st_pid:.1f} ms / {os_pid:.1f}%)')
    ax_pos.plot(t_ms, pos_lqr * 1e6, color='darkorange', lw=1.2, label=f'LQR  ({st_lqr:.1f} ms / {os_lqr:.1f}%)')
    ax_pos.plot(t_ms, pos_mpc * 1e6, color='crimson',    lw=1.2, label=f'MPC  ({st_mpc:.1f} ms / {os_mpc:.1f}%)')
    ax_pos.set_ylabel('Position [µm]')
    ax_pos.set_xlabel('Time [ms]')
    ax_pos.set_title('Step Response — position tracking')
    ax_pos.legend(fontsize=9)
    ax_pos.grid(True, alpha=0.3)

    for ax, u_arr, label, color in [
        (fig.add_subplot(gs[1, 0]), u_pid, 'PID', 'steelblue'),
        (fig.add_subplot(gs[1, 1]), u_lqr, 'LQR', 'darkorange'),
        (fig.add_subplot(gs[1, 2]), u_mpc, 'MPC', 'crimson'),
    ]:
        ax.plot(t_ms, u_arr, color=color, lw=0.8)
        ax.axhline(params.u_max, color='gray', lw=0.7, ls='--', label='±50 N limit')
        ax.axhline(params.u_min, color='gray', lw=0.7, ls='--')
        ax.set_ylabel('Force [N]')
        ax.set_xlabel('Time [ms]')
        ax.set_title(f'{label} Control Effort')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    save(fig, '01_controller_comparison.png')
    plt.close(fig)
    print()


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Constrained MPC benchmark (tight actuator limit → MPC advantage)
# ══════════════════════════════════════════════════════════════════════════════
def part3_mpc_constraint_benchmark(params):
    print("=" * 60)
    print("PART 3 — Constrained MPC Benchmark (tight u_max = 10 N)")
    print("=" * 60)
    print("  Demonstrates the key MPC advantage: under actuator saturation")
    print("  MPC predicts the trajectory and avoids over-driving, giving")
    print("  shorter settling time and less overshoot than PID/LQR.\n")

    dt       = 1e-4
    T_sim    = 0.25
    n_steps  = int(T_sim / dt)
    t_ms     = np.arange(n_steps) * dt * 1000

    A, B, C, D = stage_ss(params)
    Phi, Gamma = discretise(A, B, dt, method='zoh')

    step_size = 1e-6
    step_idx  = n_steps // 10
    r = np.zeros(n_steps)
    r[step_idx:] = step_size

    u_tight = 10.0    # tight actuator constraint [N]

    # ── PID saturated ────────────────────────────────────────────────────────
    omega_c = 2 * np.pi * 200
    pid_p   = tune_manual(omega_c, params.m, params.c, params.k)
    pid     = DiscretePID(params=pid_p, dt=dt)

    x = np.zeros(2)
    pos_pid, u_pid = np.zeros(n_steps), np.zeros(n_steps)
    rng = np.random.default_rng(1)
    for k in range(n_steps):
        y = (C @ x).item() + rng.normal(0, params.sensor_noise_std)
        u = pid.compute(r=r[k], y=y)
        u = np.clip(u, -u_tight, u_tight)      # external saturation
        x = Phi @ x + Gamma.flatten() * u
        pos_pid[k] = (C @ x).item()
        u_pid[k]   = u

    # ── LQR saturated ────────────────────────────────────────────────────────
    Q_lqr = np.diag([1e12, 1e4])
    R_lqr = np.array([[1.0]])
    P_lqr = solve_discrete_are(Phi, Gamma, Q_lqr, R_lqr)
    K_lqr = np.linalg.inv(R_lqr + Gamma.T @ P_lqr @ Gamma) @ Gamma.T @ P_lqr @ Phi

    x = np.zeros(2)
    pos_lqr, u_lqr = np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        u = float(-K_lqr @ (x - np.array([r[k], 0.0])))
        u = np.clip(u, -u_tight, u_tight)
        x = Phi @ x + Gamma.flatten() * u
        pos_lqr[k] = (C @ x).item()
        u_lqr[k]   = u

    # ── MPC with tight constraint (explicitly in optimisation) ───────────────
    mpc_p = MPCParams(N=20, Q_pos=1e10, Q_vel=1e4, R_u=1.0, R_du=0.5,
                      u_min=-u_tight, u_max=u_tight)
    mpc = StageMPC(Phi, Gamma, C, mpc_p)

    x = np.zeros(2)
    pos_mpc, u_mpc = np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        u = mpc.compute(x, r[k])
        x = Phi @ x + Gamma.flatten() * u
        pos_mpc[k] = (C @ x).item()
        u_mpc[k]   = u

    # ── Metrics ───────────────────────────────────────────────────────────────
    settle_band = 0.02 * step_size

    def settling_time_ms(pos, start):
        for i in range(start, len(pos) - 1):
            if np.all(np.abs(pos[i:] - step_size) < settle_band):
                return (i - start) * dt * 1000
        return float('inf')

    def overshoot_pct(pos, start):
        pk = np.max(pos[start:]) - step_size
        return 100 * pk / step_size if pk > 0 else 0.0

    st_pid = settling_time_ms(pos_pid, step_idx)
    st_lqr = settling_time_ms(pos_lqr, step_idx)
    st_mpc = settling_time_ms(pos_mpc, step_idx)

    print(f"  With u_max = {u_tight} N (tight):")
    print(f"  Controller  | Settling time | Overshoot")
    print(f"  ------------|---------------|----------")
    print(f"  PID+clip    | {st_pid:>8.2f} ms  | {overshoot_pct(pos_pid, step_idx):>6.1f} %")
    print(f"  LQR+clip    | {st_lqr:>8.2f} ms  | {overshoot_pct(pos_lqr, step_idx):>6.1f} %")
    print(f"  MPC (constr)| {st_mpc:>8.2f} ms  | {overshoot_pct(pos_mpc, step_idx):>6.1f} %")
    print()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"Constrained Actuator Benchmark — u_max = {u_tight} N\n"
        "MPC explicitly optimises over the constraint horizon; PID/LQR simply clip.",
        fontsize=11, fontweight='bold'
    )

    axes[0].plot(t_ms, r * 1e6, 'k:', lw=1.0, label='Reference')
    axes[0].plot(t_ms, pos_pid * 1e6, color='steelblue',  lw=1.2,
                 label=f'PID+clip  (settle {st_pid:.0f} ms)')
    axes[0].plot(t_ms, pos_lqr * 1e6, color='darkorange', lw=1.2,
                 label=f'LQR+clip  (settle {st_lqr:.0f} ms)')
    axes[0].plot(t_ms, pos_mpc * 1e6, color='crimson',    lw=1.5,
                 label=f'MPC       (settle {st_mpc:.0f} ms)')
    axes[0].set_ylabel('Position [µm]')
    axes[0].set_title('Position — constrained actuator')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_ms, u_pid, color='steelblue',  lw=0.9, label='PID+clip')
    axes[1].plot(t_ms, u_lqr, color='darkorange', lw=0.9, label='LQR+clip')
    axes[1].plot(t_ms, u_mpc, color='crimson',    lw=1.2, label='MPC')
    axes[1].axhline( u_tight, color='gray', lw=0.8, ls='--', label=f'±{u_tight} N limit')
    axes[1].axhline(-u_tight, color='gray', lw=0.8, ls='--')
    axes[1].set_ylabel('Force [N]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Control effort — MPC respects constraint explicitly')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    save(fig, '02_mpc_constraint_benchmark.png')
    plt.close(fig)
    print()


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — FRF identification
# ══════════════════════════════════════════════════════════════════════════════
def part4_frf_identification(params):
    print("=" * 60)
    print("PART 4 — FRF-Based System Identification")
    print("=" * 60)
    print("  Simulates a broadband chirp excitation experiment (no hardware).")
    print("  Computes FRF via H1 estimator, fits mass-spring-damper model.")
    print("  In practice, this workflow is used during commissioning of")
    print("  precision stages (ASML, TNO, Prodrive) before controller design.\n")

    fs      = 10_000.0    # 10 kHz sample rate
    T_id    = 20.0        # 20 s: long enough for fine frequency resolution and averaging
    t       = np.arange(int(T_id * fs)) / fs
    n_id    = len(t)

    # ── Simulate chirp excitation through the real plant ─────────────────────
    A, B, C, D = stage_ss(params)
    Phi, Gamma = discretise(A, B, 1.0/fs, method='zoh')

    u_chirp = chirp_signal(t, f_start=1.0, f_end=400.0, amplitude=2.0)

    # add output noise to mimic a sensor in a real experiment
    rng = np.random.default_rng(7)
    noise_scale = params.sensor_noise_std * 20.0    # slightly noisy FRF scenario

    x = np.zeros(2)
    y_sim = np.zeros(n_id)
    for k in range(n_id):
        x = Phi @ x + Gamma.flatten() * u_chirp[k]
        y_sim[k] = (C @ x).item() + rng.normal(0, noise_scale)

    # ── Compute FRF ──────────────────────────────────────────────────────────
    frf = compute_frf(u_chirp, y_sim, fs=fs,
                      window='hann', nperseg=16384, noverlap=8192)  # 0.61 Hz bins resolve the 11.3 Hz mode

    # ── Fit parametric model ─────────────────────────────────────────────────
    try:
        fitted = fit_mass_spring_damper(
            frf,
            freq_range=(2.0, 350.0),
            coherence_threshold=0.75,
        )
        print(f"\n  Identification quality:")
        print(f"    Fit error = {fitted.fit_error_db:.2f} dB RMS")
        print(f"    (< 3 dB considered acceptable for control design)")
    except Exception as e:
        print(f"  Model fitting failed: {e}")
        fitted = None

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plot_frf(frf, fitted=fitted, freq_range=(1.0, 400.0),
                   save_path=os.path.join(PLOT_DIR, '03_frf_identification.png'))
    plt.close(fig)
    print(f"  → saved: plots/03_frf_identification.png\n")


# ══════════════════════════════════════════════════════════════════════════════
# PART 5 — Error budget
# ══════════════════════════════════════════════════════════════════════════════
def part5_error_budget(params):
    print("=" * 60)
    print("PART 5 — Positioning Error Budget")
    print("=" * 60)
    print("  Decomposes total position error into individual disturbance")
    print("  contributors: sensor noise, floor vibration, actuator noise,")
    print("  thermal drift, computational delay.\n")

    budget = compute_error_budget(params, controller_bandwidth_hz=50.0, dt=1e-4)  # 50 Hz, as reported in README
    print_error_budget(budget)

    fig = plot_error_budget_waterfall(budget)
    save(fig, '04_error_budget.png')
    plt.close(fig)
    print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "=" * 60)
    print("  Precision Stage Control — Full Benchmark Demo")
    print("  github.com/ViswanathDas/opto-stage-control")
    print("=" * 60 + "\n")

    params = part1_parameters()
    part2_controller_comparison(params)
    part3_mpc_constraint_benchmark(params)
    part4_frf_identification(params)
    part5_error_budget(params)

    print("=" * 60)
    print("  Done.  All plots saved to: plots/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
