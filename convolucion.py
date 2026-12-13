import numpy as np


def convolucion(imagen, mascara):
    filas, columnas = imagen.shape
    filas_mascara, columnas_mascara = mascara.shape

    # Comprobar que la mascara tiene dimensiones impares
    if filas_mascara % 2 == 0 or columnas_mascara % 2 == 0:
        raise ValueError("La mascara debe tener dimensiones impares")

    # Calcular los margenes
    margen_filas = filas_mascara // 2
    margen_columnas = columnas_mascara // 2

    # Rellenar los bordes de la imagen con ceros
    imagen_ampliada = np.pad(
        imagen,
        ((margen_filas, margen_filas),
         (margen_columnas, margen_columnas)),
        mode="constant",
        constant_values=0
    )

    # Crear la imagen de salida
    resultado = np.zeros((filas, columnas), dtype=float)

    # Girar la mascara 180 grados
    mascara = np.flip(mascara)

    # Recorrer los pixeles de la imagen
    for i in range(filas):
        for j in range(columnas):

            # Obtener los pixeles vecinos
            vecindad = imagen_ampliada[
                i:i + filas_mascara,
                j:j + columnas_mascara
            ]

            # Multiplicar y sumar los valores
            resultado[i, j] = np.sum(vecindad * mascara)

    return resultado

if __name__ == "__main__":

    origen = np.array([
        [1, 2, 0, 0],
        [5, 3, 0, 4],
        [0, 0, 0, 7],
        [9, 3, 0, 0]
    ])

    mascara = np.array([[1, 1, 1]])

    resultado = convolucion(origen, mascara)

    print("Matriz original:")
    print(origen)

    print("\nMascara:")
    print(mascara)

    print("\nResultado de la convolucion:")
    print(resultado)