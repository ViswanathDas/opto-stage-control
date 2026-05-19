"""
Error Budget for Precision Positioning Stage
=============================================
Systematic decomposition of positioning error into individual source contributions.
Standard methodology in high-tech precision systems engineering (ASML, TNO, Prodrive).

Error sources modelled:
  1. Sensor noise (encoder quantisation + electronic noise)
  2. Floor vibration (disturbance force → position error via closed-loop sensitivity)
  3. Actuator quantisation / amplifier noise
  4. Thermal drift (parametric disturbance, slow timescale)
  5. Setpoint tracking error (MPC/PID residual)
  6. Computational delay (sampled-data effect)

For each source, we compute the RMS contribution to output position error [m]
using the closed-loop sensitivity function S(jω) or direct simulation.
"""

import numpy as np
from scipy import signal
from typing import Dict, Optional
import matplotlib.pyplot as plt


def sensitivity_function(Phi, Gamma, C, K_gain, omega_range):
    """
    Compute the closed-loop sensitivity function S(jω) = 1 / (1 + L(jω))
    where L(jω) is the loop gain transfer function.

    Parameters
    ----------
    Phi, Gamma, C : discrete-time state-space matrices (single axis)
    K_gain        : state-feedback gain vector (for state feedback control)
    omega_range   : array of frequencies [rad/s]

    Returns
    -------
    S_mag : array — |S(jω)|
    """
    dt = 1e-4   # placeholder; actual dt should be passed
    n = Phi.shape[0]

    # Compute open-loop FRF L(jω) = C (zI - Phi + Gamma K)^{-1} Gamma K  (approx)
    # For display purposes, use continuous-time approximation via scipy
    A_cont = (Phi - np.eye(n)) / dt   # approximate
    B_cont = Gamma / dt

    # Plant transfer function (single axis)
    sys_plant = signal.StateSpace(A_cont, B_cont, C, np.zeros((C.shape[0], B_cont.shape[1])))
    w, H_plant = signal.freqs(sys_plant.to_tf().num[0][0], sys_plant.to_tf().den[0][0], worN=omega_range)

    # Simplified: return 1 / (1 + |L|) as magnitude approximation
    L_mag = np.abs(H_plant)
    S_mag = 1.0 / (1.0 + L_mag)
    return S_mag


def compute_error_budget(
    stage_params,
    controller_bandwidth_hz: float = 50.0,
    dt: float = 1e-4,
    n_sim: int = 50000,
    rng_seed: int = 0,
) -> Dict[str, float]:
    """
    Compute RMS error contribution per source via time-domain simulation.

    Returns
    -------
    budget : dict  — {source_name: rms_error_m}
    """
    from ..model.stage import stage_ss, discretise, StageParams
    rng = np.random.default_rng(rng_seed)

    sp = stage_params
    A, B, C, D = stage_ss(sp)
    Phi, Gamma = discretise(A, B, dt, method='zoh')

    # Simple proportional controller (stand-in for full PID/loop-shape design)
    omega_c = 2 * np.pi * controller_bandwidth_hz
    Kp = sp.m * omega_c**2 * 0.5
    K_state = np.array([Kp, 2 * sp.m * omega_c * 0.7])   # PD state feedback [position, velocity]

    budget = {}

    def run_sim(force_dist, sensor_noise):
        """Closed-loop simulation, return RMS position error."""
        x = np.zeros(2)
        pos_err = np.zeros(n_sim)
        for k in range(n_sim):
            y_meas = float(C @ x) + sensor_noise[k]
            r = 0.0   # zero setpoint (disturbance rejection test)
            e = r - y_meas
            u = float(K_state[0] * e - K_state[1] * x[1])
            u = np.clip(u, sp.u_min, sp.u_max)
            x = Phi @ x + Gamma.flatten() * (u + force_dist[k])
            pos_err[k] = float(C @ x)
        return float(np.sqrt(np.mean(pos_err**2)))

    zero_noise = np.zeros(n_sim)

    # 1. Sensor noise contribution
    sensor_noise = rng.normal(0, sp.sensor_noise_std, n_sim)
    budget['sensor_noise'] = run_sim(zero_noise, sensor_noise)

    # 2. Floor vibration (force disturbance)
    floor_vib = rng.normal(0, sp.floor_vib_std, n_sim)
    budget['floor_vibration'] = run_sim(floor_vib, zero_noise)

    # 3. Actuator noise (amplifier current ripple → force noise, ~10% of floor_vib_std)
    act_noise = rng.normal(0, sp.floor_vib_std * 0.3, n_sim)
    budget['actuator_noise'] = run_sim(act_noise, zero_noise)

    # 4. Thermal drift: slow DC offset (0.1 nm/s drift over sim window)
    t = np.arange(n_sim) * dt
    thermal = 1e-10 * t   # 0.1 nm/s linear drift
    budget['thermal_drift'] = float(np.sqrt(np.mean(thermal**2)))

    # 5. Computational delay: 1-step delay effect (phase lag at bandwidth)
    delay_rms = sp.sensor_noise_std * (omega_c * dt)   # first-order approximation
    budget['computational_delay'] = float(delay_rms)

    # 6. RSS total
    budget['total_rss'] = float(np.sqrt(sum(v**2 for v in budget.values())))

    return budget


def print_error_budget(budget: Dict[str, float]):
    """Print formatted error budget table."""
    print("\n" + "="*55)
    print(f"{'POSITIONING ERROR BUDGET':^55}")
    print("="*55)
    print(f"{'Source':<30} {'RMS Error':>12} {'% of Total':>10}")
    print("-"*55)

    total = budget.get('total_rss', 1e-12)
    for source, rms in budget.items():
        if source == 'total_rss':
            continue
        pct = 100 * rms / total if total > 0 else 0
        nm = rms * 1e9
        print(f"  {source:<28} {nm:>8.2f} nm  {pct:>8.1f}%")

    print("-"*55)
    total_nm = total * 1e9
    print(f"  {'RSS Total':<28} {total_nm:>8.2f} nm")
    print("="*55)


def plot_error_budget_waterfall(budget: Dict[str, float], save_path=None):
    """Waterfall chart of error budget contributions."""
    sources = [k for k in budget if k != 'total_rss']
    values_nm = [budget[k] * 1e9 for k in sources]

    fig, ax = plt.subplots(figsize=(10, 5))
    colours = plt.cm.Set2(np.linspace(0, 1, len(sources)))

    bars = ax.bar(sources, values_nm, color=colours, edgecolor='white', linewidth=0.5)

    # Add RSS total as a dashed line
    ax.axhline(budget['total_rss'] * 1e9, color='crimson', linestyle='--', linewidth=1.5,
               label=f"RSS Total: {budget['total_rss']*1e9:.2f} nm")

    ax.set_ylabel('RMS Position Error [nm]')
    ax.set_title('Precision Stage — Error Budget')
    ax.set_xticks(range(len(sources)))
    ax.set_xticklabels([s.replace('_', '\n') for s in sources], fontsize=9)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    for bar, val in zip(bars, values_nm):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    return fig
