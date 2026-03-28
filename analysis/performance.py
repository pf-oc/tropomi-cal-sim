import numpy as np
import sys
sys.path.append('sim')
sys.path.append('cal')
from simulator import simulate_raw_frame, make_wavelength_grid
from calibration import calibrate
from solar import solar_spectrum

def compute_snr(raw_frame, cal_frame, n_rows=100):

    mean_signal = np.mean(cal_frame, axis=0)
    std_noise   = np.std(cal_frame, axis=0)
    snr = mean_signal / std_noise
    return snr

def compute_residuals(cal_frame, reference):
    """Per-pixel calibration residual relative to reference spectrum."""
    mean_recovered = np.mean(cal_frame, axis=0)
    return (mean_recovered - reference) / reference * 100

def uncertainty_budget(exposure_s, peak_signal, dark_current,
                       readout_noise, n_spatial, smear_frac):
    
    wl  = make_wavelength_grid()
    sig = solar_spectrum(wl) * peak_signal * exposure_s

    shot_noise    = np.sqrt(sig) / sig * 100
    dark_noise    = np.sqrt(dark_current * exposure_s) / sig * 100
    readout       = readout_noise / sig * 100
    smear_noise   = smear_frac * 100 * np.ones_like(sig)
    total         = np.sqrt(shot_noise**2 + dark_noise**2 +
                            readout**2 + smear_noise**2)

    return {
        'wavelength'  : wl,
        'shot'        : shot_noise,
        'dark'        : dark_noise,
        'readout'     : readout,
        'smear'       : smear_noise,
        'total'       : total,
    }

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter1d
    from simulator import (DARK_CURRENT, EXPOSURE_S, READOUT_NOISE,
                           N_SPATIAL, SMEAR_FRAC, PEAK_SIGNAL)

    rng = np.random.default_rng(42)
    raw_frame, wl, prnu = simulate_raw_frame(rng=rng)
    cal_frame = calibrate(raw_frame, prnu)
    reference = solar_spectrum(wl)

    snr       = compute_snr(raw_frame, cal_frame)
    residuals = compute_residuals(cal_frame, reference)
    budget    = uncertainty_budget(EXPOSURE_S, PEAK_SIGNAL, DARK_CURRENT,
                                   READOUT_NOISE, N_SPATIAL, SMEAR_FRAC)

    # Smooth SNR for display — per-pixel SNR is noisy due to limited spatial rows
    snr_smooth = uniform_filter1d(snr, size=20)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(wl, snr_smooth, 'k', lw=1.2)
    axes[0].set_xlabel('Wavelength (nm)')
    axes[0].set_ylabel('SNR')
    axes[0].set_title('Signal-to-noise ratio (smoothed)')
    axes[0].set_ylim(bottom=0)

    axes[1].plot(wl, residuals, 'b', lw=0.8)
    axes[1].axhline(0,    color='k', lw=0.5)
    axes[1].axhline( 1.6, color='r', lw=0.8, ls='--', label='TROPOMI ±1.6%')
    axes[1].axhline(-1.6, color='r', lw=0.8, ls='--')
    axes[1].set_xlabel('Wavelength (nm)')
    axes[1].set_ylabel('Residual (%)')
    axes[1].set_title('Calibration residual (mean over rows)')
    axes[1].legend()

    axes[2].semilogy(wl, budget['total'],   'k',  lw=1.2, label='Total')
    axes[2].semilogy(wl, budget['shot'],    'b',  lw=0.8, label='Shot')
    axes[2].semilogy(wl, budget['dark'],    'g',  lw=0.8, label='Dark')
    axes[2].semilogy(wl, budget['readout'], 'r',  lw=0.8, label='Readout')
    axes[2].semilogy(wl, budget['smear'],   '--', lw=0.8, label='Smear', color='orange')
    axes[2].set_xlabel('Wavelength (nm)')
    axes[2].set_ylabel('Noise contribution (%) — log scale')
    axes[2].set_title('Uncertainty budget')
    axes[2].legend()

    plt.tight_layout()
    plt.show()

    print(f'\nMean SNR across band:     {np.mean(snr_smooth):.1f}')
    print(f'Peak SNR:                 {np.max(snr_smooth):.1f}')
    print(f'RMS calibration residual: {np.std(residuals):.3f} %')
