import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import sys
sys.path.append('sim')
from solar import FRAUNHOFER_LINES

def gaussian(x, amp, mu, sigma, offset):
    return offset - amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def find_line_positions(spectrum, pixel_grid):
    '''
    Detect absorption line positions in pixel space by finding local minima.
    Returns pixel positions of detected lines.
    '''
    # Invert spectrum so absorption lines become peaks for find_peaks
    inverted = np.max(spectrum) - spectrum
    peaks, properties = find_peaks(inverted, height=0.05 * np.max(inverted),
                                   distance=5, prominence=0.02 * np.max(inverted))
    return pixel_grid[peaks], peaks

def fit_line_centers(spectrum, pixel_grid, peaks_idx, fit_window=8):
    '''
    Fit a Gaussian to each detected absorption line to find sub-pixel center.
    Returns array of fitted pixel centers.
    '''
    centers = []
    for p in peaks_idx:
        lo = max(0, p - fit_window)
        hi = min(len(spectrum), p + fit_window)
        x = pixel_grid[lo:hi]
        y = spectrum[lo:hi]
        try:
            p0 = [np.max(y) - np.min(y), pixel_grid[p], 2.0, np.max(y)]
            popt, _ = curve_fit(gaussian, x, y, p0=p0)
            centers.append(popt[1])
        except RuntimeError:
            centers.append(pixel_grid[p])
    return np.array(centers)

def wavelength_calibration(spectrum, degree=3):
    '''
    Fit a polynomial mapping pixel index -> wavelength using known Fraunhofer
    line positions. Follows TROPOMI ATBD Sec. 28 Chebyshev wavelength solution.

    Returns:
        wl_solution : wavelength array for each pixel
        residuals   : fit residuals in nm at each anchor line
        poly_coeffs : fitted polynomial coefficients
    '''
    n_pixels = len(spectrum)
    pixel_grid = np.arange(n_pixels)

    # Known reference wavelengths from our Fraunhofer line list
    known_wavelengths = np.array([l[0] for l in FRAUNHOFER_LINES])

    # Detect and fit line centers in pixel space
    _, peaks_idx = find_line_positions(spectrum, pixel_grid)
    pixel_centers = fit_line_centers(spectrum, pixel_grid, peaks_idx)

    # Match detected lines to known wavelengths by proximity after initial guess
    # Initial guess: linear mapping from pixel range to wavelength range
    wl_min, wl_max = 320.0, 500.0
    wl_guess = wl_min + pixel_centers / n_pixels * (wl_max - wl_min)

    matched_pixels = []
    matched_wavelengths = []
    for kw in known_wavelengths:
        diffs = np.abs(wl_guess - kw)
        if diffs.min() < 5.0:  # within 5 nm tolerance
            idx = np.argmin(diffs)
            matched_pixels.append(pixel_centers[idx])
            matched_wavelengths.append(kw)

    matched_pixels      = np.array(matched_pixels)
    matched_wavelengths = np.array(matched_wavelengths)

    # Fit polynomial pixel -> wavelength
    poly_coeffs = np.polyfit(matched_pixels, matched_wavelengths, degree)
    wl_solution = np.polyval(poly_coeffs, pixel_grid)

    # Residuals at anchor lines
    fitted_at_anchors = np.polyval(poly_coeffs, matched_pixels)
    residuals = matched_wavelengths - fitted_at_anchors

    return wl_solution, residuals, poly_coeffs, matched_pixels, matched_wavelengths


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from simulator import simulate_raw_frame, make_wavelength_grid

    rng = np.random.default_rng(42)
    raw_frame, wl_true, prnu = simulate_raw_frame(rng=rng)

    # Use mean spectrum across spatial rows
    spectrum = np.mean(raw_frame, axis=0)
    n_pixels = len(spectrum)
    pixel_grid = np.arange(n_pixels)

    wl_solution, residuals, coeffs, matched_px, matched_wl = wavelength_calibration(spectrum)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(pixel_grid, wl_true,    'k',  lw=1.2, label='True wavelength')
    axes[0].plot(pixel_grid, wl_solution,'r--', lw=1.0, label='Fitted solution')
    axes[0].scatter(matched_px, matched_wl, color='b', zorder=5, label='Anchor lines')
    axes[0].set_xlabel('Pixel')
    axes[0].set_ylabel('Wavelength (nm)')
    axes[0].set_title('Wavelength calibration solution')
    axes[0].legend()

    axes[1].scatter(matched_wl, residuals * 1000, color='k', zorder=5)
    axes[1].axhline(0, color='r', lw=0.8, ls='--')
    axes[1].set_xlabel('Wavelength (nm)')
    axes[1].set_ylabel('Residual (pm)')
    axes[1].set_title('Wavelength fit residuals')

    plt.tight_layout()
    plt.show()

    print(f'\nMatched {len(matched_wl)} anchor lines')
    print(f'Max residual: {np.max(np.abs(residuals)) * 1000:.2f} pm')
    print(f'RMS residual: {np.std(residuals) * 1000:.2f} pm')