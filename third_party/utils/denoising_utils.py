import os
from .common_utils import *


        
def get_noisy_image(img_np, sigma):
    """Adds Gaussian noise to an image.
    
    Args: 
        img_np: image, np.array with values from 0 to 1
        sigma: std of the noise
    """
    img_noisy_np = np.clip(img_np + np.random.normal(scale=sigma, size=img_np.shape), 0, 1).astype(np.float32)
    img_noisy_pil = np_to_pil(img_noisy_np)

    return img_noisy_pil, img_noisy_np

def get_noisy_image_poisson(img_np, peak=30):
    """Adds Poisson noise to an image.

    Args:
        img_np: image, np.array with values from 0 to 1
        peak: photon count (larger = less noise)
    """
    # scale to photon count
    img_scaled = img_np * peak

    # Poisson sampling
    img_noisy_np = np.random.poisson(img_scaled) / peak

    # clip to [0,1]
    img_noisy_np = np.clip(img_noisy_np, 0, 1).astype(np.float32)

    img_noisy_pil = np_to_pil(img_noisy_np)

    return img_noisy_pil, img_noisy_np

def get_noisy_image_pink(img_np, sigma=0.05, alpha=1.0, eps=1e-3):
    """
    Adds pink / colored noise to an image.

    Args:
        img_np: image, np.array with values from 0 to 1, shape [C, H, W]
        sigma: std of the added noise
        alpha: spectral decay parameter
               alpha=0: white noise
               alpha=1: pink noise, power ~ 1/f
               alpha=2: brown/red noise, power ~ 1/f^2
        eps: small number to avoid division by zero
    """

    C, H, W = img_np.shape

    # Generate white Gaussian noise
    white = np.random.normal(size=img_np.shape).astype(np.float32)

    # Frequency grid
    fy = np.fft.fftfreq(H).reshape(H, 1)
    fx = np.fft.fftfreq(W).reshape(1, W)
    freq = np.sqrt(fx ** 2 + fy ** 2)

    # Avoid singularity at zero frequency
    freq = np.maximum(freq, eps)

    # Pink noise filter:
    # power ~ 1 / f^alpha
    # amplitude ~ 1 / f^(alpha/2)
    filt = 1.0 / (freq ** (alpha / 2.0))

    pink_noise = np.zeros_like(img_np, dtype=np.float32)

    for c in range(C):
        F = np.fft.fft2(white[c])
        F_filtered = F * filt
        noise_c = np.real(np.fft.ifft2(F_filtered))

        pink_noise[c] = noise_c

    # Normalize noise to have std = sigma
    pink_noise = pink_noise - pink_noise.mean()
    pink_noise = pink_noise / (pink_noise.std() + 1e-8)
    pink_noise = sigma * pink_noise

    img_noisy_np = np.clip(img_np + pink_noise, 0, 1).astype(np.float32)
    img_noisy_pil = np_to_pil(img_noisy_np)

    return img_noisy_pil, img_noisy_np




def get_noisy_image_impulse(img_np, p=0.1):
    """
    Adds impulse / salt-and-pepper noise.

    Args:
        img_np: image, np.array with values from 0 to 1, shape [C, H, W]
        p: probability of corrupted pixels.
           p=0.1 means 10% pixels are corrupted.
    """

    img_noisy_np = img_np.copy()

    # random mask
    rand = np.random.rand(*img_np.shape)

    # half salt, half pepper
    pepper_mask = rand < (p / 2)
    salt_mask = (rand >= (p / 2)) & (rand < p)

    img_noisy_np[pepper_mask] = 0.0
    img_noisy_np[salt_mask] = 1.0

    img_noisy_np = img_noisy_np.astype(np.float32)
    img_noisy_pil = np_to_pil(img_noisy_np)

    return img_noisy_pil, img_noisy_np