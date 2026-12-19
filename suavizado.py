import numpy as np

from convolucion import convolucion


def suavizar(imagen, tamano):

    # Crear la mascara de suavizado mediante la media
    mascara = np.ones((tamano, tamano)) / (tamano * tamano)

    return convolucion(imagen, mascara)


def suavizar_gaussiano(imagen):

    # Crear la mascara de suavizado gaussiano
    mascara = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ]) / 16

    return convolucion(imagen, mascara)