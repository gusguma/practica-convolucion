import numpy as np
from scipy import ndimage

from convolucion import convolucion


def comprobar_resultado(nombre, resultado, esperado):
    if np.allclose(resultado, esperado):
        print(nombre + ": CORRECTO")
    else:
        print(nombre + ": ERROR")
        print("Resultado obtenido:")
        print(resultado)
        print("Resultado esperado:")
        print(esperado)
        raise AssertionError(nombre)


def test_ejemplo_profesor():
    imagen = np.array([
        [1, 2, 0, 0],
        [5, 3, 0, 4],
        [0, 0, 0, 7],
        [9, 3, 0, 0]
    ])

    mascara = np.array([[1, 1, 1]])

    esperado = np.array([
        [3, 3, 2, 0],
        [8, 8, 7, 4],
        [0, 0, 7, 7],
        [12, 12, 3, 0]
    ])

    resultado = convolucion(imagen, mascara)

    comprobar_resultado(
        "Prueba 1 - Ejemplo del profesor",
        resultado,
        esperado
    )


def test_identidad():
    imagen = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    mascara = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ])

    resultado = convolucion(imagen, mascara)

    comprobar_resultado(
        "Prueba 2 - Mascara identidad",
        resultado,
        imagen
    )


def test_suavizado():
    imagen = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    mascara = np.ones((3, 3)) / 9

    esperado = np.array([
        [12, 21, 16],
        [27, 45, 33],
        [24, 39, 28]
    ]) / 9

    resultado = convolucion(imagen, mascara)

    comprobar_resultado(
        "Prueba 3 - Mascara de suavizado",
        resultado,
        esperado
    )


def test_mascara_no_simetrica():
    imagen = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    mascara = np.array([[1, 0, -1]])

    esperado = np.array([
        [2, 2, -2],
        [5, 2, -5],
        [8, 2, -8]
    ])

    resultado = convolucion(imagen, mascara)

    comprobar_resultado(
        "Prueba 4 - Mascara no simetrica",
        resultado,
        esperado
    )


def test_comparacion_scipy():
    imagen = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ], dtype=float)

    mascara = np.array([
        [1, 2, 0],
        [0, 1, 0],
        [-1, -2, 0]
    ])

    resultado = convolucion(imagen, mascara)

    esperado = ndimage.convolve(
        imagen,
        mascara,
        mode="constant",
        cval=0.0
    )

    comprobar_resultado(
        "Prueba 5 - Comparacion con SciPy",
        resultado,
        esperado
    )


def test_dimensiones_pares():
    imagen = np.ones((3, 3))
    mascara = np.ones((2, 2))

    try:
        convolucion(imagen, mascara)
    except ValueError:
        print("Prueba 6 - Dimensiones pares: CORRECTO")
        return

    raise AssertionError("La mascara par deberia rechazarse")


if __name__ == "__main__":
    print("Validacion de la operacion de convolucion\n")

    test_ejemplo_profesor()
    test_identidad()
    test_suavizado()
    test_mascara_no_simetrica()
    test_comparacion_scipy()
    test_dimensiones_pares()

    print("\nTodas las pruebas realizadas correctamente")