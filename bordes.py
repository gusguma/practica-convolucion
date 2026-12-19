import numpy as np

from convolucion import convolucion


def detectar_bordes(imagen):

    mascara_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    mascara_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])

    # Calcular los gradientes
    gradiente_x = convolucion(imagen, mascara_x)
    gradiente_y = convolucion(imagen, mascara_y)

    # Calcular la magnitud del gradiente
    magnitud = np.sqrt(gradiente_x ** 2 + gradiente_y ** 2)

    return gradiente_x, gradiente_y, magnitud


def detectar_bordes_laplaciana(imagen):

    mascara = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ])

    return convolucion(imagen, mascara)


def detectar_pasos_por_cero(laplaciana, umbral=0.1):

    filas, columnas = laplaciana.shape

    resultado = np.zeros((filas, columnas))

    for i in range(1, filas - 1):
        for j in range(1, columnas - 1):

            vecindad = laplaciana[i-1:i+2, j-1:j+2]

            minimo = np.min(vecindad)
            maximo = np.max(vecindad)

            # Comprobar si existe un cambio de signo
            if minimo < 0 and maximo > 0:

                # Descartar cambios de poca intensidad
                if maximo - minimo >= umbral:
                    resultado[i, j] = 1

    return resultado