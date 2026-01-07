import numpy as np

def fourier_coeffs(z: np.ndarray) -> np.ndarray:
    """
    Calculates the Fourier coefficients of the given points.
    """
    return np.fft.fft(z) / len(z)

def reconstruct(c: np.ndarray, M: int, t: np.ndarray) -> np.ndarray:
    """
    Reconstructs the curve from the Fourier coefficients with modes from -M to M.
    """
    N = len(c)
    z_rec = np.zeros_like(t, dtype=np.complex128)
    for n in range(-M, M + 1):
        z_rec += c[n % N] * np.exp(1j * n * t)
    return z_rec
