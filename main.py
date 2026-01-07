import numpy as np
from src.utils import (
    load_outline_lonlat,
    lonlat_to_xy,
    resample_polyline_uniform,
    center_and_scale,
    fourier_coeffs,
)
from src.realtime_vispy import run_vispy_realtime

def main():
    M = 250
    N_SAMPLES = 3500

    lonlat = load_outline_lonlat()
    xy = lonlat_to_xy(lonlat)
    samples = resample_polyline_uniform(xy, n_samples=N_SAMPLES)

    z = samples[:, 0] + 1j * samples[:, 1]
    z = center_and_scale(z)

    c = fourier_coeffs(z)

    run_vispy_realtime(c, M=M, frames=1400, top_k_visual=400)

if __name__ == "__main__":
    main()
