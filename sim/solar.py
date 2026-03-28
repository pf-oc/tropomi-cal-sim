import numpy as np
import matplotlib.pyplot as plt

FRAUNHOFER_LINES = [
    (393.4, 0.90, 0.8),
    (396.8, 0.85, 0.8),
    (410.2, 0.60, 0.6),
    (422.7, 0.55, 0.6),
    (434.0, 0.65, 0.6),
    (486.1, 0.70, 0.7),
]

def planck(wl_nm, T=5778.0):
    wl_m = wl_nm * 1e-9
    h, c, k = 6.626e-34, 3e8, 1.381e-23
    B = 1.0 / (wl_m**5 * (np.exp((h*c)/(wl_m*k*T)) - 1.0))
    return B / B.max()

def solar_spectrum(wl_nm):
    spec = planck(wl_nm)
    for wl0, depth, width in FRAUNHOFER_LINES:
        spec *= (1.0 - depth * np.exp(-0.5 * ((wl_nm - wl0) / width)**2))
    return spec

if __name__ == "__main__":
    wl = np.linspace(320, 500, 1000)
    spec = solar_spectrum(wl)
    plt.plot(wl, spec, 'k', lw=0.8)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Normalised radiance")
    plt.title("Synthetic solar spectrum")
    plt.tight_layout()
    plt.show()