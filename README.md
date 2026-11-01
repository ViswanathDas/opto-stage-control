# Optomechatronic Precision Stage Control and Error Budget

[![tests](https://github.com/ViswanathDas/opto-stage-control/actions/workflows/tests.yml/badge.svg)](https://github.com/ViswanathDas/opto-stage-control/actions/workflows/tests.yml)

Simulation and analysis of a 2-DOF precision positioning stage — the kind found in wafer handlers, optical inspection equipment, and semiconductor lithography systems. Covers closed-loop control design (PID, LQR, MPC benchmark), FRF-based system identification (on simulated data), and systematic error budgeting using industry-standard RSS decomposition.

## Background

Precision positioning systems in semiconductor manufacturing must track nanometre-scale setpoints while rejecting mechanical disturbances from vibrating floors, actuator noise, and sensor noise. The engineering challenge is not just "make it track" — it is to systematically understand and budget every error source so that system performance can be predicted before hardware is built.

This project builds a simulation environment for a 2-DOF stage, implements a progression of controllers, and performs the kind of error budget analysis used across the Dutch precision engineering sector. Motivated directly by work at VDL Group on ASML wafer-handler subsystems.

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

| Error Source | RMS Contribution | Share of Variance |
|---|---|---|
| Sensor noise | 0.85 nm | 86.9% |
| Thermal drift | 0.29 nm | 10.1% |
| Computational delay | 0.16 nm | 3.0% |
| Floor vibration | < 0.01 nm | < 0.1% |
| Actuator noise | < 0.01 nm | < 0.1% |
| **RSS Total** | **0.91 nm** | **100%** |

Independent sources add in variance, so each share is (contribution / total)². Sensor noise is the dominant contributor, 0.85 nm of the 0.91 nm total. This tells you where to invest: better encoder resolution or averaging reduces the system error directly, while floor isolation gives negligible benefit at this bandwidth.

Reproduce with `python notebooks/stage_control_demo.py` (Part 5) or `pytest tests/` (fixed random seed).

### FRF identification (simulated chirp, 20 s at 10 kHz, H1 estimator, 0.61 Hz bins)

| Parameter | True | Identified |
|---|---|---|
| Mass m | 2.00 kg | 1.99 kg |
| Stiffness k | 10,000 N/m | 9,899 N/m |
| Natural frequency | 11.25 Hz | 11.21 Hz |
| Damping ratio ζ | 0.071 | 0.057 |
| Fit error (RMS magnitude) | | 0.17 dB |

The actuator gain is treated as known, because from an FRF alone only m, c and k relative to the actuator gain are identifiable. The fit minimises the complex log error (magnitude and phase) over bins with coherence above 0.75. Damping is the hardest parameter to identify on a lightly damped mode: the window smears the resonance peak, so ζ comes out about 20 percent low. An earlier version used 4.9 Hz bins, which could not resolve the 11.3 Hz mode and biased the natural frequency by 6 percent. The regression test in `tests/test_frf.py` guards against that.

### Assumptions and limits

- Everything here is **simulation**. The FRF is estimated from simulated swept-sine excitation with added sensor noise, not measured on hardware.
- Sensor noise, floor vibration and actuator noise are propagated through the closed loop in a time-domain simulation.
- Thermal drift (0.1 nm/s linear ramp) and computational delay (one-sample lag, first-order approximation) are analytic estimates added to the budget, not simulated through the loop. With integral action a slow drift would be largely rejected, so the thermal term is conservative.
- Single axis, rigid-body plus one mode. No cross-coupling between axes.

### What the demo covers

The `notebooks/stage_control_demo.py` script runs five sections:

1. Stage model characterisation — natural frequency, damping ratio, open-loop step response, Bode plot (ωn = 70.7 rad/s, ζ = 0.071)
2. Controller comparison (PID / LQR / MPC) on a 1 µm step move — side-by-side step response with settling time and overshoot metrics
3. Constrained MPC benchmark — actuator force limit enforcement, constraint satisfaction visualisation
4. FRF identification — simulated swept-sine excitation, H1 estimator via Welch cross-spectrum, coherence, parametric model fitting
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
├── tests/          # pytest: error budget, model, controllers, FRF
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
H1 = Sxy / Sxx minimises output noise bias. For a stage experiment (simulated here), the excitation (swept sine) is clean and the position measurement is noisy — this is exactly the regime where H1 is optimal. Coherence γ² → 1 across the frequency band confirms the linear model is an adequate description of the system.

## Tech Stack

Python 3.11+ / NumPy / SciPy / cvxpy + OSQP / matplotlib / pytest

## Tests

```bash
pytest tests/ -q
```

The tests pin the numbers quoted in this README (error budget at 50 Hz, stage parameters, FRF identification), so a change that moves a result fails CI instead of silently going out of date.

## Relevance

Motivated by my work at VDL Group on ASML wafer-handler testing and diagnostics. The error budget methodology and FRF identification approach reflect standard practice in the Dutch high-tech precision manufacturing sector.

## Background Reading

- Skogestad and Postlethwaite — *Multivariable Feedback Control* (sensitivity functions, loop shaping)
- Franklin, Powell and Emami-Naeini — *Feedback Control of Dynamic Systems*
- Oomen (TU/e) lecture notes on precision motion control
