# Optomechatronic Precision Stage Control & Error Budget

Simulation and analysis of a 2-DOF precision positioning stage — the kind found in wafer handlers, optical inspection equipment, and semiconductor lithography systems. Covers closed-loop control design (PID → loop shaping → MPC benchmark), frequency-domain analysis, Frequency Response Function (FRF) identification, and systematic error budgeting.

## Background

Precision positioning systems in semiconductor and high-tech manufacturing must track nanometre-scale setpoints while rejecting mechanical disturbances (vibration floors, actuator noise, sensor noise) and meeting tight bandwidth requirements. The engineering challenge is not just "make it track" — it is to systematically understand and budget every error source, so that system performance can be predicted before hardware is built.

This project builds a simulation environment for a 2-DOF stage, implements a progression of controllers, and performs the kind of error budget analysis that is standard practice at ASML, TNO, and Prodrive Technologies. Directly motivated by my work at VDL on ASML wafer-handler subsystems.

## Project Structure

```
opto-stage-control/
├── src/
│   ├── model/          # 2-DOF stage dynamics (mass-spring-damper, rigid body)
│   ├── controller/     # PID, loop shaping, MPC (state-space)
│   ├── analysis/       # FRF identification, sensitivity functions, error budget
│   └── utils/          # Bode/Nyquist plots, step response helpers
├── notebooks/          # Interactive demos, error budget walkthrough
├── data/               # Simulated FRF data, disturbance spectra
├── tests/
└── docs/               # Error budget methodology, control design notes
```

## Key Features

- **Stage dynamics model**: 2-DOF mass-spring-damper (X + Y axis); parametric model with tuneable stiffness, damping, actuator gain, and sensor noise floor
- **Controller progression**:
  - PID baseline (manual tuning + Ziegler-Nichols)
  - Loop shaping (open-loop gain/phase margin design)
  - State-space LQR
  - MPC benchmark (comparison with classical designs)
- **FRF identification**: Swept-sine excitation → frequency response estimation → model fitting; simulates what a real system identification experiment produces
- **Error budget**: Systematic decomposition of positioning error into contributions from sensor noise, floor vibration, actuator quantisation, thermal drift — tabulated and visualised as a waterfall chart
- **Sensitivity analysis**: S(jω), T(jω), CS(jω) functions; disturbance rejection and noise amplification trade-off

## Tech Stack

- Python 3.11+
- NumPy, SciPy (state-space, LTI systems, signal processing)
- control (Python Control Systems Library)
- cvxpy (MPC formulation)
- matplotlib (Bode, Nyquist, step response, error budget plots)
- pytest

## Key Analysis Outputs

- Open-loop vs closed-loop step response comparison
- Bode plot: loop gain with gain/phase margin annotations
- Sensitivity function S(jω) — bandwidth and disturbance rejection
- FRF: identified model vs truth comparison
- Error budget table: per-source RMS contribution → total system RMS

## Running the Demo

```bash
pip install -r requirements.txt
python notebooks/stage_control_demo.py     # full controller comparison
python notebooks/error_budget.py           # error budget walkthrough
```

## Status

Active development. Stage model and PID controller implemented. Loop shaping and error budget in progress.

## Relevance

This project is directly motivated by experience at VDL Group, supporting ASML wafer-handler subsystem diagnostics. The modelling and analysis approach reflects standard practice in the Dutch high-tech precision manufacturing sector (ASML, TNO, Prodrive, VDL ETG).

## Background Reading

- Skogestad & Postlethwaite — *Multivariable Feedback Control* (sensitivity functions, loop shaping)
- Franklin, Powell & Emami-Naeini — *Feedback Control of Dynamic Systems*
- Oomen (TU/e) lecture notes on motion control systems
