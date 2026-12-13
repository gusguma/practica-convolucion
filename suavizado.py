import numpy as np

from convolucion import convolucion


def suavizar(imagen, tamano):
    # Crear la mascara de suavizado
    mascara = np.ones((tamano, tamano)) / (tamano * tamano)

    # Aplicar nuestra funcion de convolucion
    return convolucion(imagen, mascara)