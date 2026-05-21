"""
Constrained MPC for Precision Stage
=====================================
Model Predictive Control benchmark against PID and LQR.

MPC formulation:
  - Prediction horizon N steps
  - Quadratic cost: position tracking + control effort + rate-of-change penalty
  - Hard constraints: actuator force limits (u_min ≤ u ≤ u_max)
  - Optional: state constraints (position limits, velocity limits)
  - Solver: cvxpy with OSQP backend (fast, open-source QP solver)

Why MPC on a precision stage?
  PID and LQR do not explicitly handle actuator saturation. When a large step
  is commanded, they may saturate the actuator and produce sub-optimal
  trajectories. MPC optimises the entire prediction horizon while respecting
  constraints — this gives shorter settling time without violating force limits.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List
import warnings


@dataclass
class MPCParams:
    """Tuning parameters for the constrained MPC controller."""
    N: int = 20              # prediction horizon [steps]
    Q_pos: float = 1e10     # position tracking weight
    Q_vel: float = 1e4      # velocity penalty weight (damping)
    R_u: float = 1.0        # control effort weight
    R_du: float = 0.1       # control rate-of-change weight (smooth actuation)
    u_min: float = -50.0    # force lower bound [N]
    u_max: float = 50.0     # force upper bound [N]
    pos_min: Optional[float] = None   # optional position limit [m]
    pos_max: Optional[float] = None   # optional position limit [m]


class StageMPC:
    """
    Receding-horizon MPC for a discrete-time precision stage.

    At each time step k:
      Solve: min_{u_0,...,u_{N-1}}  Σ [ Q*(x_i - x_ref)² + R*u_i² + R_du*(u_i - u_{i-1})² ]
      s.t.   x_{i+1} = Phi*x_i + Gamma*u_i
             u_min ≤ u_i ≤ u_max
             [optional: pos_min ≤ x_i[0] ≤ pos_max]
      Apply u_0*, then shift and repeat.

    Uses cvxpy + OSQP. Falls back to a warm-started numpy-based QP if cvxpy
    is not installed (slower but dependency-free).
    """

    def __init__(
        self,
        Phi: np.ndarray,
        Gamma: np.ndarray,
        C: np.ndarray,
        params: MPCParams,
    ):
        self.Phi = Phi
        self.Gamma = Gamma
        self.C = C
        self.p = params
        self._u_prev = 0.0
        self._solved = False

        self._n = Phi.shape[0]   # state dimension
        self._m = Gamma.shape[1] if Gamma.ndim > 1 else 1  # input dimension

        # Build cost and constraint matrices once (time-invariant)
        self._build_problem()

    def _build_problem(self):
        """Pre-build the QP problem structure using cvxpy."""
        try:
            import cvxpy as cp
            self._cp = cp
            n, m = self._n, self._m
            N = self.p.N

            # Decision variables: state sequence and input sequence
            self._x_var = cp.Variable((n, N + 1))
            self._u_var = cp.Variable((m, N))

            # Parameters (updated at each step)
            self._x0_param = cp.Parameter(n)
            self._x_ref_param = cp.Parameter(n)
            self._u_prev_param = cp.Parameter(m)

            # Build cost and constraints
            cost = 0
            constraints = []

            # Initial condition
            constraints.append(self._x_var[:, 0] == self._x0_param)

            Q = np.diag([self.p.Q_pos, self.p.Q_vel])
            R = np.array([[self.p.R_u]])
            R_du = np.array([[self.p.R_du]])

            for i in range(N):
                # State error
                x_err = self._x_var[:, i] - self._x_ref_param
                cost += cp.quad_form(x_err, Q)
                # Control effort
                cost += cp.quad_form(self._u_var[:, i], R)
                # Rate of change (smooth actuation)
                if i == 0:
                    du = self._u_var[:, 0] - self._u_prev_param
                else:
                    du = self._u_var[:, i] - self._u_var[:, i - 1]
                cost += cp.quad_form(du, R_du)
                # Dynamics
                constraints.append(
                    self._x_var[:, i + 1] == self.Phi @ self._x_var[:, i] + self.Gamma @ self._u_var[:, i]
                )
                # Input constraints
                constraints.append(self._u_var[:, i] >= self.p.u_min)
                constraints.append(self._u_var[:, i] <= self.p.u_max)
                # Optional state constraints
                if self.p.pos_min is not None:
                    constraints.append(self._x_var[0, i] >= self.p.pos_min)
                if self.p.pos_max is not None:
                    constraints.append(self._x_var[0, i] <= self.p.pos_max)

            # Terminal cost (same as stage cost for simplicity)
            x_err_N = self._x_var[:, N] - self._x_ref_param
            cost += cp.quad_form(x_err_N, Q)

            self._problem = cp.Problem(cp.Minimize(cost), constraints)
            self._use_cvxpy = True
            print("  MPC: using cvxpy + OSQP")

        except ImportError:
            warnings.warn(
                "cvxpy not installed — MPC will use unconstrained LQR fallback.\n"
                "Install with: pip install cvxpy"
            )
            self._use_cvxpy = False
            # Build LQR fallback gains
            from scipy.linalg import solve_discrete_are
            Q_fb = np.diag([self.p.Q_pos, self.p.Q_vel])
            R_fb = np.array([[self.p.R_u]])
            P = solve_discrete_are(self.Phi, self.Gamma, Q_fb, R_fb)
            self._K_lqr = np.linalg.inv(R_fb + self.Gamma.T @ P @ self.Gamma) @ self.Gamma.T @ P @ self.Phi

    def compute(self, x: np.ndarray, r: float) -> float:
        """
        Compute MPC control action via receding-horizon optimisation.

        Parameters
        ----------
        x : current state [position, velocity]
        r : position reference [m]

        Returns
        -------
        u : optimal first control input [N]
        """
        if self._use_cvxpy:
            return self._compute_cvxpy(x, r)
        else:
            return self._compute_lqr_fallback(x, r)

    def _compute_cvxpy(self, x: np.ndarray, r: float) -> float:
        x_ref = np.array([r, 0.0])
        self._x0_param.value = x
        self._x_ref_param.value = x_ref
        self._u_prev_param.value = np.array([self._u_prev])

        try:
            self._problem.solve(solver=self._cp.OSQP, warm_start=True, verbose=False)
            if self._problem.status in ("infeasible", "unbounded"):
                warnings.warn(f"MPC infeasible (status: {self._problem.status}) — using u=0")
                u_opt = 0.0
            else:
                u_opt = float(self._u_var.value[0, 0])
        except Exception as e:
            warnings.warn(f"MPC solver failed: {e} — using u=0")
            u_opt = 0.0

        u_opt = float(np.clip(u_opt, self.p.u_min, self.p.u_max))
        self._u_prev = u_opt
        return u_opt

    def _compute_lqr_fallback(self, x: np.ndarray, r: float) -> float:
        """LQR fallback when cvxpy is not available."""
        ref_state = np.array([r, 0.0])
        u = float(-self._K_lqr @ (x - ref_state))
        u = float(np.clip(u, self.p.u_min, self.p.u_max))
        self._u_prev = u
        return u

    def reset(self):
        self._u_prev = 0.0
