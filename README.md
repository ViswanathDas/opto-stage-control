# Optomechatronic Precision Stage Control and Error Budget

Simulation and analysis of a 2-DOF precision positioning stage — the kind found in wafer handlers, optical inspection equipment, and semiconductor lithography systems. Covers closed-loop control design (PID, LQR, MPC benchmark), FRF-based system identification, and systematic error budgeting using industry-standard RSS decomposition.

## Background

Precision positioning systems in semiconductor manufacturing must track nanometre-scale setpoints while rejecting mechanical disturbances from vibrating floors, actuator noise, and sensor noise. The engineering challenge is not just "make it track" — it is to systematically understand and budget every error source so that system performance can be predicted before hardware is built.

This project builds a simulation environment for a 2-DOF stage, implements a progression of controllers, and performs the kind of error budget analysis that is standard practice at ASML, TNO, and Prodrive Technologies. Motivated directly by work at VDL Group on ASML wafer-handler subsystems.

## System Parameters

```
Mass-spring-damper (one axis):
  m  = 2.0 kg      Moving mass (optical carriage)
  k  = 10,000 N/m  Stiffness (air bearing / flexible mount)
  c  = 20.0 N·s/m  Viscous damping

Derived:
  wn   = 70.7 rad/s (11.3 Hz)   Natural frequency
  zeta = 0.071                   Damping ratio (lightly damped)

Actuator: u_max = +/- 50 N (voice coil)
Sensor:   5 nm RMS noise, 1 nm resolution (encoder)
```

## Results

### Error Budget (RSS decomposition, 50 Hz closed-loop bandwidth)

| Error Source | RMS Contribution | % of Total |
|---|---|---|
| Sensor noise | 0.85 nm | 93.2% |
| Thermal drift | 0.29 nm | 31.8% |
| Computational delay | 0.16 nm | 17.3% |
| Floor vibration | < 0.01 nm | < 0.1% |
| Actuator quantisation | < 0.01 nm | < 0.1% |
| **RSS Total** | **0.91 nm** | |

Sensor noise dominates at 93% of total RSS error. This tells you exactly where to invest improvement: better encoder resolution or averaging reduces system error directly. Floor isolation, by contrast, gives negligible benefit at this bandwidth.

### What the demo covers

The `notebooks/stage_control_demo.py` script runs five sections:

1. Stage model characterisation — natural frequency, damping ratio, open-loop step response, Bode plot (ωn = 70.7 rad/s, ζ = 0.071)
2. Controller comparison (PID / LQR / MPC) on a 1 µm step move — side-by-side step response with settling time and overshoot metrics
3. Constrained MPC benchmark — actuator force limit enforcement, constraint satisfaction visualisation
4. FRF identification — swept-sine excitation, H1 estimator via Welch cross-spectrum, coherence, parametric model fitting
5. Error budget — RSS decomposition into noise/vibration/delay/drift sources, waterfall chart

## Project Structure

```
opto-stage-control/
├── src/
│   ├── model/          # 2-DOF stage dynamics (state-space, ZOH discretisation)
│   ├── controller/     # PID (anti-windup, derivative filter), LQR (DARE), MPC (cvxpy/OSQP)
│   ├── identification/ # FRF estimation: H1 estimator, coherence, parametric fitting
│   ├── analysis/       # Error budget (RSS), sensitivity functions
│   └── utils/          # Bode/Nyquist plots, step response helpers
├── notebooks/
│   └── stage_control_demo.py  # Full 5-part demo — run this
├── tests/
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python notebooks/stage_control_demo.py
```

Plots are saved to `plots/`.

## Key Engineering Points

**Why is sensor noise the dominant error source?**
At 50 Hz bandwidth, the closed-loop sensitivity S(jω) attenuates most disturbances well. But sensor noise passes through the complementary sensitivity T(jω) ≈ 1 within the bandwidth — it cannot be rejected without also losing tracking bandwidth. This fundamental trade-off (S + T = 1) explains why high-precision systems invest in encoder quality, not just stiffer controllers.

**Why RSS and not worst-case?**
Worst-case (sum of all error magnitudes) is correct for deterministic bounded errors. But when error sources are statistically independent, their variances add — so the total RMS is the RSS of contributions. This is the standard in precision engineering because it gives a more realistic budget without excessive conservatism.

**Why does the MPC constrain force explicitly?**
Classical PID saturates the output as an afterthought — the integrator winds up before clamping kicks in. MPC includes the actuator constraint in the optimisation problem, so the solution never exceeds 50 N by construction. This matters for voice-coil stages where excess current causes coil heating and thermal expansion — additional positioning error.

**Why H1 estimator for FRF identification?**
H1 = Sxy / Sxx minimises output noise bias. For a stage experiment, the excitation (swept sine) is clean and the position measurement is noisy — this is exactly the regime where H1 is optimal. Coherence γ² → 1 across the frequency band confirms the linear model is an adequate description of the system.

## Tech Stack

Python 3.11+ / NumPy / SciPy / cvxpy + OSQP / matplotlib / pytest

## Relevance

Directly motivated by experience at VDL Group supporting ASML wafer-handler diagnostics. The error budget methodology and FRF identification approach reflect standard practice in the Dutch high-tech precision manufacturing sector.

## Background Reading

- Skogestad and Postlethwaite — *Multivariable Feedback Control* (sensitivity functions, loop shaping)
- Franklin, Powell and Emami-Naeini — *Feedback Control of Dynamic Systems*
- Oomen (TU/e) lecture notes on precision motion control
