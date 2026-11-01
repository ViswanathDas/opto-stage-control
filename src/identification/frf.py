"""
FRF-Based System Identification for Precision Stages
=====================================================
Frequency Response Function (FRF) measurement and model fitting.

In precision motion systems (ASML, TNO, Prodrive), the standard commissioning
workflow is:
  1. Inject a broadband excitation (chirp or random noise)
  2. Measure input force and output position simultaneously
  3. Compute FRF:  H(jω) = Y(jω) / U(jω)
  4. Fit a parametric model (mass-spring-damper) to the estimated FRF
  5. Use the fitted model to design and validate a controller

This module covers steps 1–4.
"""

import numpy as np
from scipy import signal
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import Optional, Tuple
import matplotlib.pyplot as plt


# ── Excitation Signals ─────────────────────────────────────────────────────────

def chirp_signal(
    t: np.ndarray,
    f_start: float = 1.0,
    f_end: float = 500.0,
    amplitude: float = 1.0,
) -> np.ndarray:
    """
    Linear frequency-sweep (chirp) excitation signal.

    Covers the full frequency range of interest in one sweep.
    Standard tool in precision engineering commissioning.

    Parameters
    ----------
    t : time vector [s]
    f_start, f_end : frequency range [Hz]
    amplitude : signal amplitude [N] (force)
    """
    return amplitude * signal.chirp(t, f0=f_start, f1=f_end, t1=t[-1], method="linear")


def multisine_signal(
    t: np.ndarray,
    freqs_hz: np.ndarray,
    amplitude: float = 1.0,
    random_phases: bool = True,
    rng_seed: int = 42,
) -> np.ndarray:
    """
    Multisine excitation: sum of sinusoids at specified frequencies.

    Advantage over chirp: energy concentrated at chosen frequencies,
    crest factor can be minimised by optimising phases.

    Parameters
    ----------
    t : time vector [s]
    freqs_hz : array of frequencies to excite [Hz]
    """
    rng = np.random.default_rng(rng_seed)
    phases = rng.uniform(0, 2 * np.pi, len(freqs_hz)) if random_phases else np.zeros(len(freqs_hz))
    u = np.zeros_like(t)
    for f, phi in zip(freqs_hz, phases):
        u += np.sin(2 * np.pi * f * t + phi)
    return amplitude * u / np.sqrt(len(freqs_hz))   # normalise RMS


def random_noise_signal(
    n: int,
    amplitude: float = 1.0,
    rng_seed: int = 0,
) -> np.ndarray:
    """White Gaussian noise excitation. Simple, broadband, unbiased."""
    rng = np.random.default_rng(rng_seed)
    return amplitude * rng.standard_normal(n)


# ── FRF Computation ────────────────────────────────────────────────────────────

@dataclass
class FRFResult:
    """Container for an estimated FRF."""
    freqs: np.ndarray       # frequency array [Hz]
    H: np.ndarray           # complex FRF  H(jω)
    coherence: np.ndarray   # coherence γ²(f) — quality indicator [0, 1]
    magnitude_db: np.ndarray
    phase_deg: np.ndarray


def compute_frf(
    u: np.ndarray,
    y: np.ndarray,
    fs: float,
    window: str = "hann",
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None,
) -> FRFResult:
    """
    Compute the FRF H(jω) = Syu(jω) / Suu(jω) using Welch's averaged
    cross-spectrum method (H1 estimator).

    Parameters
    ----------
    u : input signal (force) [N]
    y : output signal (position) [m]
    fs : sample rate [Hz]
    window : windowing function for spectral estimation
    nperseg : FFT segment length (None → auto-select ~1024 or len/8)
    noverlap : overlap between segments (None → 50%)

    Returns
    -------
    FRFResult with frequency, complex FRF, coherence
    """
    n = len(u)
    if nperseg is None:
        nperseg = min(1024, n // 8)
    if noverlap is None:
        noverlap = nperseg // 2

    # Cross-spectrum Syu and auto-spectrum Suu
    f, Suu = signal.csd(u, u, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap)
    _, Syu = signal.csd(u, y, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap)
    _, Syy = signal.csd(y, y, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap)

    # H1 estimator: minimises output noise effect
    H = Syu / (Suu + 1e-300)

    # Coherence γ²(f) = |Syu|² / (Suu · Syy)
    # γ² = 1 → perfectly linear system; γ² < 0.9 → noise or nonlinearity
    coherence = np.abs(Syu)**2 / (np.abs(Suu) * np.abs(Syy) + 1e-300)

    return FRFResult(
        freqs=f,
        H=H,
        coherence=coherence,
        magnitude_db=20 * np.log10(np.abs(H) + 1e-300),
        phase_deg=np.angle(H, deg=True),
    )


# ── Model Fitting ──────────────────────────────────────────────────────────────

@dataclass
class FittedModel:
    """Result of parametric model fit to estimated FRF."""
    m: float        # mass [kg]
    c: float        # damping [N·s/m]
    k: float        # stiffness [N/m]
    k_act: float    # actuator gain [–]
    fit_error_db: float   # RMS fit error in dB
    H_fitted: np.ndarray  # complex FRF of fitted model


def _mass_spring_damper_frf(freqs_hz: np.ndarray, m: float, c: float, k: float, k_act: float) -> np.ndarray:
    """
    Compute FRF of a 1-DOF mass-spring-damper:
        H(jω) = k_act / (m (jω)² + c (jω) + k)
    """
    omega = 2 * np.pi * freqs_hz
    s = 1j * omega
    return k_act / (m * s**2 + c * s + k)


def fit_mass_spring_damper(
    frf: FRFResult,
    freq_range: Tuple[float, float] = (5.0, 300.0),
    coherence_threshold: float = 0.8,
    initial_guess: Optional[dict] = None,
    k_act: Optional[float] = 1.0,
    verbose: bool = True,
) -> FittedModel:
    """
    Fit a 1-DOF mass-spring-damper model H(s) = k_act / (m s^2 + c s + k)
    to an estimated FRF.

    Notes
    -----
    * From an FRF alone only the ratios m/k_act, c/k_act and k/k_act are
      identifiable. By default the actuator gain is treated as known
      (calibrated, k_act = 1.0) so that m, c and k come out in physical
      units. Pass k_act=None to fit it as well (then only the ratios and
      the natural frequency / damping ratio are meaningful).
    * The cost is the complex log error |log H_model - log H_est|^2, which
      weights magnitude (in decades) and phase equally across frequency, so
      the fit is not dominated by the resonance peak.
    * Parameters are optimised in log space, which keeps them positive.
    * Only bins inside freq_range with coherence >= threshold are used.
    """
    mask = (
        (frf.freqs >= freq_range[0]) &
        (frf.freqs <= freq_range[1]) &
        (frf.coherence >= coherence_threshold)
    )
    f_fit = frf.freqs[mask]
    H_est = frf.H[mask]

    if len(f_fit) < 10:
        raise ValueError(
            f"Too few valid frequency bins for fitting ({len(f_fit)}). "
            f"Check coherence_threshold and freq_range."
        )

    fit_ka = k_act is None

    if initial_guess is None:
        # Low-frequency asymptote gives k_act/k, the peak gives omega_n.
        mag = np.abs(H_est)
        omega_n_est = 2 * np.pi * f_fit[np.argmax(mag)]
        ka0 = 1.0 if fit_ka else k_act
        k0 = ka0 / max(mag[0], 1e-300)
        m0 = k0 / omega_n_est**2
        c0 = 0.05 * 2 * np.sqrt(m0 * k0)
        p0 = [m0, c0, k0] + ([ka0] if fit_ka else [])
    else:
        p0 = [initial_guess["m"], initial_guess["c"], initial_guess["k"]]
        if fit_ka:
            p0.append(initial_guess.get("k_act", 1.0))

    log_H_est = np.log(H_est)

    def unpack(theta):
        vals = np.exp(theta)
        m, c, k = vals[:3]
        ka = vals[3] if fit_ka else k_act
        return m, c, k, ka

    def cost(theta):
        m, c, k, ka = unpack(theta)
        H_model = _mass_spring_damper_frf(f_fit, m, c, k, ka)
        d = np.log(H_model) - log_H_est
        d = d.real + 1j * np.angle(np.exp(1j * d.imag))  # wrap phase error
        return float(np.mean(np.abs(d) ** 2))

    result = minimize(cost, np.log(p0), method="Nelder-Mead",
                      options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000})
    m_fit, c_fit, k_fit, ka_fit = unpack(result.x)
    H_fitted_full = _mass_spring_damper_frf(frf.freqs, m_fit, c_fit, k_fit, ka_fit)

    # Fit quality: RMS magnitude error in dB over the fitted bins
    H_fitted_range = _mass_spring_damper_frf(f_fit, m_fit, c_fit, k_fit, ka_fit)
    err_db = 20 * np.log10(np.abs(H_fitted_range)) - 20 * np.log10(np.abs(H_est))
    fit_error = float(np.sqrt(np.mean(err_db**2)))

    if verbose:
        omega_n = np.sqrt(k_fit / m_fit)
        zeta = c_fit / (2 * np.sqrt(m_fit * k_fit))
        print("\n  FRF Fit Results:")
        print(f"  Mass m          = {m_fit:.4f} kg")
        print(f"  Damping c       = {c_fit:.2f} N·s/m")
        print(f"  Stiffness k     = {k_fit:.1f} N/m")
        print(f"  Actuator gain   = {ka_fit:.4f}" + ("  (fitted)" if fit_ka else "  (assumed known)"))
        print(f"  Natural freq ωn = {omega_n/(2*np.pi):.2f} Hz")
        print(f"  Damping ratio ζ = {zeta:.4f}")
        print(f"  Fit error (RMS) = {fit_error:.2f} dB")

    return FittedModel(m=m_fit, c=c_fit, k=k_fit, k_act=ka_fit,
                       fit_error_db=fit_error, H_fitted=H_fitted_full)


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_frf(
    frf: FRFResult,
    fitted: Optional[FittedModel] = None,
    freq_range: Tuple[float, float] = (1.0, 500.0),
    save_path: Optional[str] = None,
):
    """
    Bode plot of estimated FRF with optional fitted model overlay.
    Bottom panel shows coherence (quality indicator).
    """
    mask = (frf.freqs >= freq_range[0]) & (frf.freqs <= freq_range[1])
    f = frf.freqs[mask]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("FRF Measurement & Model Fit — Precision Stage", fontsize=12, fontweight="bold")

    # Magnitude
    axes[0].semilogx(f, frf.magnitude_db[mask], color="steelblue", lw=1.0, label="Estimated (H1)")
    if fitted is not None:
        mag_fit = 20 * np.log10(np.abs(fitted.H_fitted[mask]) + 1e-300)
        axes[0].semilogx(f, mag_fit, color="crimson", lw=1.5, linestyle="--",
                         label=f"Fitted (err={fitted.fit_error_db:.1f} dB RMS)")
    axes[0].set_ylabel("Magnitude [dB]")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, which="both", alpha=0.25)

    # Phase
    axes[1].semilogx(f, frf.phase_deg[mask], color="steelblue", lw=1.0)
    if fitted is not None:
        phase_fit = np.angle(fitted.H_fitted[mask], deg=True)
        axes[1].semilogx(f, phase_fit, color="crimson", lw=1.5, linestyle="--")
    axes[1].set_ylabel("Phase [deg]")
    axes[1].set_yticks([-360, -270, -180, -90, 0, 90])
    axes[1].grid(True, which="both", alpha=0.25)

    # Coherence
    axes[2].semilogx(f, frf.coherence[mask], color="seagreen", lw=1.0)
    axes[2].axhline(0.9, color="orange", lw=0.8, linestyle="--", label="0.9 threshold")
    axes[2].set_ylim([0, 1.05])
    axes[2].set_ylabel("Coherence γ²")
    axes[2].set_xlabel("Frequency [Hz]")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
