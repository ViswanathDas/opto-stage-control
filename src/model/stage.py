"""
2-DOF Precision Stage Dynamics Model
======================================
Mass-spring-damper model for a precision positioning stage (X and Y axes decoupled).
Represents the core mechanical plant found in semiconductor wafer handlers,
optical inspection stages, and lithography systems.

State (per axis):   [position, velocity]  → full state [x, x_dot, y, y_dot]
Input (per axis):   force [N]
Output (measured):  position via encoder [m] + noise

Model:
    m * x_ddot + c * x_dot + k * x = F_x + F_dist_x
    m * y_ddot + c * y_dot + k * y = F_y + F_dist_y
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StageParams:
    """Physical parameters for a 2-DOF precision stage."""
    # Mechanical
    m: float = 2.0          # moving mass [kg]
    k: float = 1e4          # stiffness [N/m]  (flexible mount / air bearing)
    c: float = 20.0         # damping [N·s/m]

    # Actuator
    k_act: float = 1.0      # actuator gain [N/V] (or N/A for voice coil)
    u_max: float = 50.0     # max actuator force [N]
    u_min: float = -50.0

    # Sensor (encoder)
    encoder_res: float = 1e-9    # position resolution [m] (1 nm)
    sensor_noise_std: float = 5e-9  # position noise std [m] (5 nm 1-sigma)

    # Disturbance
    floor_vib_std: float = 1e-8  # floor vibration force std [N]


def stage_ss(params: StageParams):
    """
    Return (A, B, C, D) continuous-time state-space matrices for one axis.

    State:  [position [m], velocity [m/s]]
    Input:  force [N]
    Output: position [m]
    """
    m, c, k = params.m, params.c, params.k
    A = np.array([[0,      1     ],
                  [-k/m,  -c/m  ]])
    B = np.array([[0       ],
                  [1.0/m  ]])
    C = np.array([[1, 0]])
    D = np.zeros((1, 1))
    return A, B, C, D


def stage_ss_2dof(params: StageParams):
    """
    Return (A, B, C, D) for the full 2-DOF stage (X + Y axes decoupled).

    State:  [x, x_dot, y, y_dot]
    Input:  [F_x, F_y]
    Output: [x, y]
    """
    A1, B1, C1, D1 = stage_ss(params)
    n = A1.shape[0]
    m = B1.shape[1]

    A = np.block([[A1, np.zeros((n, n))],
                  [np.zeros((n, n)), A1]])
    B = np.block([[B1, np.zeros((n, m))],
                  [np.zeros((n, m)), B1]])
    C = np.block([[C1, np.zeros((1, n))],
                  [np.zeros((1, n)), C1]])
    D = np.zeros((2, 2))
    return A, B, C, D


def discretise(A, B, dt, method='euler'):
    """
    Discretise continuous-time (A, B) pair.

    Parameters
    ----------
    method : 'euler' | 'zoh'
        'zoh' uses scipy.linalg.expm for zero-order hold (more accurate for larger dt)
    """
    if method == 'euler':
        n = A.shape[0]
        Phi = np.eye(n) + A * dt
        Gamma = B * dt
    elif method == 'zoh':
        from scipy.linalg import expm
        n = A.shape[0]
        m = B.shape[1]
        M = np.zeros((n + m, n + m))
        M[:n, :n] = A
        M[:n, n:] = B
        eM = expm(M * dt)
        Phi  = eM[:n, :n]
        Gamma = eM[:n, n:]
    else:
        raise ValueError(f"Unknown discretisation method: {method}")
    return Phi, Gamma


def natural_frequency(params: StageParams) -> float:
    """Return undamped natural frequency ω_n [rad/s]."""
    return np.sqrt(params.k / params.m)


def damping_ratio(params: StageParams) -> float:
    """Return damping ratio ζ [-]."""
    omega_n = natural_frequency(params)
    return params.c / (2 * params.m * omega_n)


def bandwidth_estimate(params: StageParams) -> float:
    """
    Estimate open-loop -3dB bandwidth from second-order system parameters.
    Returns ω_bw [rad/s].
    """
    omega_n = natural_frequency(params)
    zeta = damping_ratio(params)
    # For 2nd order: -3dB freq ≈ omega_n * sqrt(1 - 2*zeta^2 + sqrt(4*zeta^4 - 4*zeta^2 + 2))
    val = 1 - 2*zeta**2 + np.sqrt(4*zeta**4 - 4*zeta**2 + 2)
    return omega_n * np.sqrt(val)
