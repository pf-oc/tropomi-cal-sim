import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import sys
sys.path.append('sim')
sys.path.append('cal')
sys.path.append('analysis')
from solar import solar_spectrum
from simulator import simulate_raw_frame, make_wavelength_grid
from simulator import (DARK_CURRENT, EXPOSURE_S, READOUT_NOISE,
                       N_SPATIAL, SMEAR_FRAC, PEAK_SIGNAL,
                       WL_MIN, WL_MAX)
from calibration import calibrate
from wavelength import wavelength_calibration
from performance import compute_snr, compute_residuals, uncertainty_budget

rng = np.random.default_rng(42)

# ── 1. Solar reference spectrum ───────────────────────────────────────────────
wl = make_wavelength_grid()
solar = solar_spectrum(wl)

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(wl, solar, 'k', lw=0.9)
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Normalised radiance')
ax.set_title('Synthetic solar reference spectrum (UVIS band, 320–500 nm)')
ax.annotate('Ca II K  393.4 nm', xy=(393.4, 0.12), xytext=(340, 0.3),
            fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.6))
ax.annotate('Ca II H  396.8 nm', xy=(396.8, 0.15), xytext=(340, 0.2),
            fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.6))
ax.annotate('H β  486.1 nm',     xy=(486.1, 0.33), xytext=(455, 0.2),
            fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.6))
plt.tight_layout()
plt.savefig('notebook/fig1_solar_spectrum.png', dpi=150)
plt.show()

# ── 2. Raw detector frame ─────────────────────────────────────────────────────
raw_frame, wl, prnu = simulate_raw_frame(rng=rng)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
im = axes[0].imshow(raw_frame, aspect='auto', origin='lower',
                    extent=[WL_MIN, WL_MAX, 0, N_SPATIAL], cmap='viridis')
plt.colorbar(im, ax=axes[0], label='Counts (e⁻)')
axes[0].set_xlabel('Wavelength (nm)')
axes[0].set_ylabel('Spatial pixel')
axes[0].set_title('Raw detector frame (Level 0)')

axes[1].plot(wl, raw_frame[50, :], 'k', lw=0.8)
axes[1].set_xlabel('Wavelength (nm)')
axes[1].set_ylabel('Counts (e⁻)')
axes[1].set_title('Single spatial row — raw signal')
plt.tight_layout()
plt.savefig('notebook/fig2_raw_frame.png', dpi=150)
plt.show()

# ── 3. Calibration pipeline ───────────────────────────────────────────────────
cal_frame = calibrate(raw_frame, prnu)
reference = solar_spectrum(wl)
print(f'Max PRNU perturbation: {np.max(np.abs(cal_frame[50,:] - reference)) / np.max(reference) * 100:.3f} %')
recovered = np.mean(cal_frame, axis=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(wl, reference, 'k', lw=1.2, label='Reference')
axes[0].plot(wl, recovered, 'r', lw=0.8, alpha=0.8, label='Recovered')
axes[0].set_xlabel('Wavelength (nm)')
axes[0].set_ylabel('Normalised radiance')
axes[0].set_title('Reference vs calibrated spectrum')
axes[0].legend()

residuals = compute_residuals(cal_frame, reference)
axes[1].plot(wl, residuals, 'b', lw=0.8)
axes[1].axhline(0,    color='k', lw=0.5)
axes[1].axhline( 1.6, color='r', lw=0.8, ls='--', label='TROPOMI ±1.6%')
axes[1].axhline(-1.6, color='r', lw=0.8, ls='--')
axes[1].set_xlabel('Wavelength (nm)')
axes[1].set_ylabel('Residual (%)')
axes[1].set_title('Radiometric calibration residual')
axes[1].legend()
plt.tight_layout()
plt.savefig('notebook/fig3_calibration.png', dpi=150)
plt.show()

# ── 4. Wavelength calibration ─────────────────────────────────────────────────
spectrum = np.mean(raw_frame, axis=0)
pixel_grid = np.arange(len(spectrum))
wl_solution, residuals_wl, coeffs, matched_px, matched_wl = wavelength_calibration(spectrum)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(pixel_grid, wl,          'k',  lw=1.2, label='True wavelength')
axes[0].plot(pixel_grid, wl_solution, 'r--', lw=1.0, label='Fitted solution')
axes[0].scatter(matched_px, matched_wl, color='b', zorder=5, s=40, label='Anchor lines')
axes[0].set_xlabel('Pixel')
axes[0].set_ylabel('Wavelength (nm)')
axes[0].set_title('Wavelength calibration solution')
axes[0].legend()

axes[1].scatter(matched_wl, residuals_wl * 1000, color='k', zorder=5, s=40)
axes[1].axhline(0, color='r', lw=0.8, ls='--')
axes[1].set_xlabel('Wavelength (nm)')
axes[1].set_ylabel('Residual (pm)')
axes[1].set_title(f'Wavelength fit residuals  (RMS = {np.std(residuals_wl)*1000:.1f} pm)')
plt.tight_layout()
plt.savefig('notebook/fig4_wavelength_cal.png', dpi=150)
plt.show()

# ── 5. Performance summary ────────────────────────────────────────────────────
snr    = compute_snr(raw_frame, cal_frame)
snr_sm = uniform_filter1d(snr, size=20)
budget = uncertainty_budget(EXPOSURE_S, PEAK_SIGNAL, DARK_CURRENT,
                            READOUT_NOISE, N_SPATIAL, SMEAR_FRAC)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(wl, snr_sm, 'k', lw=1.2)
axes[0].set_xlabel('Wavelength (nm)')
axes[0].set_ylabel('SNR')
axes[0].set_title(f'Signal-to-noise ratio  (mean = {np.mean(snr_sm):.0f})')
axes[0].set_ylim(bottom=0)

axes[1].semilogy(wl, budget['total'],   'k',  lw=1.2, label='Total')
axes[1].semilogy(wl, budget['shot'],    'b',  lw=0.8, label='Shot')
axes[1].semilogy(wl, budget['dark'],    'g',  lw=0.8, label='Dark')
axes[1].semilogy(wl, budget['readout'], 'r',  lw=0.8, label='Readout')
axes[1].semilogy(wl, budget['smear'],   '--', lw=0.8, label='Smear', color='orange')
axes[1].set_xlabel('Wavelength (nm)')
axes[1].set_ylabel('Noise contribution (%) — log scale')
axes[1].set_title('Uncertainty budget')
axes[1].legend()
plt.tight_layout()
plt.savefig('notebook/fig5_performance.png', dpi=150)
plt.show()

print('\n── Performance summary ──────────────────────────')
print(f'Mean SNR:                 {np.mean(snr_sm):.1f}')
print(f'Peak SNR:                 {np.max(snr_sm):.1f}')
print(f'RMS radiometric residual: {np.std(compute_residuals(cal_frame, reference)):.3f} %')
print(f'RMS wavelength residual:  {np.std(residuals_wl)*1000:.2f} pm')
print(f'Wavelength anchor lines:  {len(matched_wl)}')