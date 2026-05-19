"""
PID Controller for Precision Stage
====================================
Discrete-time PID with anti-windup, derivative filtering, and configurable tuning.

Tuning methods included:
  - Manual (direct Kp, Ki, Kd specification)
  - Ziegler-Nichols (from ultimate gain/period)
  - Cohen-Coon (from step response parameters)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class PIDParams:
    Kp: float = 1000.0     # proportional gain [N/m]
    Ki: float = 5000.0     # integral gain [N/(m·s)]
    Kd: float = 50.0       # derivative gain [N·s/m]
    N: float  = 20.0       # derivative filter coefficient
    u_min: float = -50.0   # output saturation min [N]
    u_max: float = 50.0    # output saturation max [N]


class DiscretePID:
    """
    Discrete-time PID controller with:
    - Derivative on measurement (avoids derivative kick on setpoint change)
    - First-order derivative filter (bandwidth limited by N)
    - Conditional integration anti-windup (clamping)
    """

    def __init__(self, params: PIDParams, dt: float):
        self.p = params
        self.dt = dt
        self._integral = 0.0
        self._y_prev = None         # previous measurement (for derivative on measurement)
        self._deriv_state = 0.0    # derivative filter state

    def compute(self, r: float, y: float) -> float:
        """
        Compute control output.

        Parameters
        ----------
        r : float  Reference (setpoint) [m]
        y : float  Measured output [m]

        Returns
        -------
        u : float  Control force [N]
        """
        p = self.p
        dt = self.dt

        e = r - y  # tracking error

        # Derivative on measurement (filtered)
        if self._y_prev is None:
            dy_dt_raw = 0.0
        else:
            dy_dt_raw = (y - self._y_prev) / dt

        # First-order filter on derivative: τ_f = 1/(N·Kd/Kp) or just direct filter
        alpha = p.N * dt / (1.0 + p.N * dt)
        self._deriv_state = (1 - alpha) * self._deriv_state + alpha * dy_dt_raw
        d_term = -p.Kd * self._deriv_state   # negative because derivative of measurement

        # Proportional + derivative (unsaturated)
        u_pd = p.Kp * e + d_term

        # Integral with anti-windup (clamping)
        u_unsat = u_pd + p.Ki * self._integral
        u_sat = np.clip(u_unsat, p.u_min, p.u_max)

        # Only integrate when not saturated (conditional integration)
        saturated = (u_unsat > p.u_max and e > 0) or (u_unsat < p.u_min and e < 0)
        if not saturated:
            self._integral += e * dt

        self._y_prev = y
        return float(u_sat)

    def reset(self):
        self._integral = 0.0
        self._y_prev = None
        self._deriv_state = 0.0


def tune_ziegler_nichols(Ku: float, Tu: float, controller_type: str = 'pid') -> PIDParams:
    """
    Ziegler-Nichols tuning from ultimate gain Ku and ultimate period Tu [s].

    Parameters
    ----------
    Ku : float  Ultimate gain (gain at stability boundary)
    Tu : float  Ultimate period [s]
    controller_type : 'p' | 'pi' | 'pid'
    """
    if controller_type == 'p':
        return PIDParams(Kp=0.5 * Ku, Ki=0.0, Kd=0.0)
    elif controller_type == 'pi':
        return PIDParams(Kp=0.45 * Ku, Ki=0.54 * Ku / Tu, Kd=0.0)
    elif controller_type == 'pid':
        return PIDParams(
            Kp=0.60 * Ku,
            Ki=1.20 * Ku / Tu,
            Kd=0.075 * Ku * Tu,
        )
    else:
        raise ValueError(f"Unknown controller type: {controller_type}")


def tune_manual(omega_c: float, m: float, c: float, k: float) -> PIDParams:
    """
    Manual loop-shaping-inspired PID tuning.

    Target crossover frequency omega_c [rad/s].
    Places zero at ~ omega_c / 5 (below crossover) and
    derivative action for phase lead near crossover.
    """
    Kp = m * omega_c**2 / 3      # rough rule: Kp ≈ plant gain at omega_c
    Ti = 5.0 / omega_c           # integral time constant
    Td = 0.1 / omega_c           # derivative time constant
    Ki = Kp / Ti
    Kd = Kp * Td
    return PIDParams(Kp=Kp, Ki=Ki, Kd=Kd)
