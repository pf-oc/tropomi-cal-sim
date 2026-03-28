import numpy as np
import sys
sys.path.append('sim')
from simulator import (N_SPATIAL, N_SPECTRAL, DARK_CURRENT,
                       EXPOSURE_S, READOUT_NOISE, SMEAR_FRAC,
                       make_wavelength_grid, simulate_raw_frame)
from solar import solar_spectrum

def make_dark_frame(rng=None):
    """Simulate a dark frame: same exposure, no light."""
    if rng is None:
        rng = np.random.default_rng(0)
    dark_mean = DARK_CURRENT * EXPOSURE_S * np.ones((N_SPATIAL, N_SPECTRAL))
    return rng.poisson(dark_mean).astype(float)

def dark_subtraction(frame, dark_frame):
    """Subtract dark frame from raw signal."""
    return frame - dark_frame

def smear_correction(frame):
    """Reverse smear by subtracting estimated smear contribution."""
    smear = SMEAR_FRAC * np.sum(frame, axis=0, keepdims=True) / N_SPATIAL
    return frame - smear

def flatfield_correction(frame, prnu):
    """Divide by PRNU map to correct pixel-to-pixel sensitivity variation."""
    return frame / prnu

def radiometric_calibration(frame, peak_signal, exposure_s):
    """Convert electron counts to normalised radiance units."""
    return frame / (peak_signal * exposure_s)

def calibrate(raw_frame, prnu, peak_signal=8e5, prnu_noise=0.005):
    dark = make_dark_frame()

    # Step 1: dark subtraction
    frame = dark_subtraction(raw_frame, dark)

    # Step 2: smear correction
    frame = smear_correction(frame)

    # Step 3: flat-field with imperfect PRNU estimate
    rng = np.random.default_rng(99)
    prnu_estimated = prnu * rng.normal(1.0, prnu_noise, size=prnu.shape)
    frame = flatfield_correction(frame, prnu_estimated)

    # Step 4: radiometric calibration
    frame = radiometric_calibration(frame, peak_signal, EXPOSURE_S)

    return frame

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    raw_frame, wl, prnu = simulate_raw_frame(rng=rng)
    cal_frame = calibrate(raw_frame, prnu)

    reference = solar_spectrum(wl)
    recovered = cal_frame[50, :]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(wl, reference, 'k', lw=1.2, label='Reference')
    axes[0].plot(wl, recovered, 'r', lw=0.8, alpha=0.7, label='Recovered')
    axes[0].set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Normalised radiance")
    axes[0].set_title("Reference vs recovered spectrum")
    axes[0].legend()

    residual = (recovered - reference) / reference * 100
    axes[1].plot(wl, residual, 'b', lw=0.8)
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].axhline(1.6,  color='r', lw=0.8, ls='--', label='TROPOMI spec (+1.6%)')
    axes[1].axhline(-1.6, color='r', lw=0.8, ls='--', label='TROPOMI spec (-1.6%)')
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Residual (%)")
    axes[1].set_title("Calibration residual")
    axes[1].legend()

    plt.tight_layout()
    plt.show()