# spectrometer-cal-sim

Simulator and calibration pipeline for a push-broom imaging spectrometer, 
modelled on the TROPOMI UVIS instrument (Sentinel-5P). Built to understand 
the Level 0 → Level 1b processing chain described in the TROPOMI L01b ATBD 
(S5P-KNMI-L01B-0009-SD), to which TNO contributed.

---

## Overview

The project has two parts:

**Forward model** (`sim/`) — generates a synthetic raw 2D detector frame 
(spatial × spectral pixels) from a known solar reference spectrum, with 
realistic noise added at each physical stage.

**Calibration pipeline** (`cal/`, `analysis/`) — works backwards from the 
raw frame to recover calibrated radiance, following the UVN correction 
sequence from the ATBD.

---

## Noise model

Noise sources implemented, in order of application:

- Pixel response non-uniformity (PRNU) — each pixel has slightly different 
  sensitivity, drawn from a normal distribution (σ = 2%)
- Dark current — thermal electrons, Poisson distributed (ATBD Sec. 22.7)
- Shot noise — Poisson noise on the total electron count
- Smear — charge bleed during frame transfer (ATBD Sec. 22.10)
- Readout noise — Gaussian electronics noise

---

## Calibration pipeline

Corrections applied in the order from ATBD Sec. 19.1:

1. Dark subtraction
2. Smear correction
3. PRNU / flat-field correction — using an estimated flat-field with 0.5% 
   measurement noise, to simulate imperfect knowledge from a ground campaign
4. Radiometric calibration — converts electron counts to normalised radiance

Wavelength calibration fits a degree-3 polynomial to Fraunhofer absorption 
line positions detected in the raw spectrum (ATBD Sec. 28).

---

## Results

| Metric | Value |
|---|---|
| Mean SNR across UVIS band | 197 |
| RMS radiometric residual | 0.049 % |
| TROPOMI radiometric requirement | ±1.6 % |
| Wavelength calibration RMS | 6.2 pm |
| Anchor lines matched | 6 |

---

## What's not implemented

These ATBD corrections are skipped

- Nonlinearity (Sec. 22.4)
- Charge transfer efficiency (Sec. 22.6)
- Residual correction (Secs. 22.8–22.9)
- Straylight (Sec. 24.1)
- Optical degradation (Sec. 24.6)

---

## Structure
```
sim/
  solar.py          solar reference spectrum (Planck blackbody + Fraunhofer lines)
  simulator.py      raw detector frame generation
cal/
  calibration.py    dark, smear, PRNU, radiometric calibration
  wavelength.py     wavelength solution via Fraunhofer line fitting
analysis/
  performance.py    SNR curves, residuals, uncertainty budget
notebook/
  demo.py           full pipeline walkthrough
```

---
