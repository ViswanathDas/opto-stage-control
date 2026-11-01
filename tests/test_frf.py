"""FRF identification on simulated chirp data recovers the stage parameters."""
import numpy as np
import pytest

from src.model.stage import StageParams, stage_ss, discretise, natural_frequency
from src.identification.frf import chirp_signal, compute_frf, fit_mass_spring_damper


def test_frf_fit_recovers_natural_frequency():
    p = StageParams()
    fs, T = 10_000.0, 20.0
    t = np.arange(int(T * fs)) / fs
    A, B, C, D = stage_ss(p)
    Phi, Gamma = discretise(A, B, 1.0 / fs, method="zoh")
    u = chirp_signal(t, f_start=1.0, f_end=400.0, amplitude=2.0)
    rng = np.random.default_rng(7)
    x = np.zeros(2)
    y = np.zeros(len(t))
    for k in range(len(t)):
        x = Phi @ x + Gamma.flatten() * u[k]
        y[k] = (C @ x).item() + rng.normal(0, p.sensor_noise_std * 20.0)
    frf = compute_frf(u, y, fs=fs, window="hann", nperseg=16384, noverlap=8192)
    fit = fit_mass_spring_damper(frf, freq_range=(2.0, 350.0),
                                 coherence_threshold=0.75, verbose=False)
    wn_fit = np.sqrt(fit.k / fit.m)
    zeta_fit = fit.c / (2 * np.sqrt(fit.k * fit.m))
    assert wn_fit == pytest.approx(natural_frequency(p), rel=0.01)
    assert fit.m == pytest.approx(p.m, rel=0.05)
    assert fit.k == pytest.approx(p.k, rel=0.05)
    assert zeta_fit == pytest.approx(0.071, abs=0.02)
    assert fit.fit_error_db < 3.0
