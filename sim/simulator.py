import numpy as np
from solar import solar_spectrum

# Detector parameters
N_SPATIAL    = 100
N_SPECTRAL   = 500
WL_MIN       = 320.0
WL_MAX       = 500.0
EXPOSURE_S   = 1.0
DARK_CURRENT = 10.0
READOUT_NOISE= 100.0
FULL_WELL    = 1.2e6
PEAK_SIGNAL  = 8e5
SMEAR_FRAC   = 0.01

def make_wavelength_grid():
    return np.linspace(WL_MIN, WL_MAX, N_SPECTRAL)

def simulate_raw_frame(rng=None):
    if rng is None:
        rng = np.random.default_rng(42)

    wl = make_wavelength_grid()
    solar = solar_spectrum(wl)

    # True signal: solar spectrum scaled to detector electron counts
    signal_e = solar * PEAK_SIGNAL * EXPOSURE_S
    signal_2d = np.tile(signal_e, (N_SPATIAL, 1))

    # Pixel response non-uniformity: each pixel has slightly different sensitivity
    prnu = rng.normal(1.0, 0.02, size=signal_2d.shape)
    signal_2d = signal_2d * prnu

    # Noise sources: dark current, shot noise, smear, readout noise
    dark = rng.poisson(DARK_CURRENT * EXPOSURE_S * np.ones_like(signal_2d))
    signal_2d = signal_2d + dark
    signal_2d = rng.poisson(np.maximum(signal_2d, 0)).astype(float)
    smear = SMEAR_FRAC * np.sum(signal_2d, axis=0, keepdims=True) / N_SPATIAL
    signal_2d = signal_2d + smear
    signal_2d = signal_2d + rng.normal(0, READOUT_NOISE, size=signal_2d.shape)

    # Clip to full well capacity
    signal_2d = np.clip(signal_2d, 0, FULL_WELL)

    return signal_2d, wl, prnu

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    frame, wl, _ = simulate_raw_frame()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(frame, aspect='auto', origin='lower',
                   extent=[WL_MIN, WL_MAX, 0, N_SPATIAL])
    axes[0].set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Spatial pixel")
    axes[0].set_title("Raw detector frame")

    axes[1].plot(wl, frame[50, :], 'k', lw=0.8)
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Counts (electrons)")
    axes[1].set_title("Single row spectrum (row 50)")

    plt.tight_layout()
    plt.show()