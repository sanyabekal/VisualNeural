import numpy as np

def apply_fft(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20*np.log(np.abs(fshift) + 1)
    return magnitude_spectrum / np.max(magnitude_spectrum)
