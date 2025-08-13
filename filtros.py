import numpy as np
from scipy.ndimage import convolve

def gaussian_filter(size, sigma):
    """Gera um filtro gaussiano de tamanho `size` e desvio padrão `sigma`."""
    kernel = np.fromfunction(
        lambda x, y: (1 / (2 * np.pi * sigma ** 2)) * 
                     np.exp(-((x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2) / (2 * sigma ** 2)),
        (size, size)
    )
    return kernel / np.sum(kernel)  # Normaliza o filtro

def conv(image, kernel):
    """Aplica a convolução da imagem com o kernel."""
    return convolve(image, kernel, mode='nearest')
