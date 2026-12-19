import numpy as np
import matplotlib.pyplot as plt

from imagenes import (
    cargar_imagen,
    convertir_escala_grises,
    informacion_imagen
)

from suavizado import suavizar, suavizar_gaussiano

from bordes import (
    detectar_bordes,
    detectar_bordes_laplaciana,
    detectar_pasos_por_cero
)


def main():
    print("Practica 3 - Operacion de convolucion")

    # Imagen para suavizado
    imagen_ruidosa = cargar_imagen("gato_ruidoso.png")
    imagen_ruidosa = convertir_escala_grises(imagen_ruidosa)

    print("\nImagen ruidosa:")
    informacion_imagen(imagen_ruidosa)

    # Imagen para deteccion de bordes
    imagen_bordes = cargar_imagen("monedas.jpg")
    imagen_bordes = convertir_escala_grises(imagen_bordes)

    print("\nImagen de monedas:")
    informacion_imagen(imagen_bordes)

    # Suavizado
    suavizado3 = suavizar(imagen_ruidosa, 3)
    suavizado5 = suavizar(imagen_ruidosa, 5)
    suavizado7 = suavizar(imagen_ruidosa, 7)
    gaussiano = suavizar_gaussiano(imagen_ruidosa)

    # Visualizacion del suavizado
    fig, ax = plt.subplots(ncols=5, figsize=(18, 5))
    fig.suptitle("Suavizado y reduccion de ruido")

    ax[0].imshow(imagen_ruidosa, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Imagen original")

    ax[1].imshow(suavizado3, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("Media 3x3")

    ax[2].imshow(suavizado5, cmap="gray", vmin=0, vmax=1)
    ax[2].set_title("Media 5x5")

    ax[3].imshow(suavizado7, cmap="gray", vmin=0, vmax=1)
    ax[3].set_title("Media 7x7")

    ax[4].imshow(gaussiano, cmap="gray", vmin=0, vmax=1)
    ax[4].set_title("Gaussiano 3x3")

    for imagen in ax:
        imagen.axis("off")

    plt.tight_layout()

    # Deteccion de bordes mediante Sobel
    gradiente_x, gradiente_y, magnitud = detectar_bordes(
        imagen_bordes
    )

    # Escala comun para comparar los dos gradientes
    maximo_gradiente = max(
        np.max(np.abs(gradiente_x)),
        np.max(np.abs(gradiente_y))
    )

    # Visualizacion de Sobel
    fig, ax = plt.subplots(ncols=4, figsize=(16, 5))
    fig.suptitle("Deteccion de bordes basada en gradiente - Sobel")

    ax[0].imshow(imagen_bordes, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Imagen original")

    ax[1].imshow(
        np.abs(gradiente_x),
        cmap="gray",
        vmin=0,
        vmax=maximo_gradiente
    )
    ax[1].set_title("Gradiente X")

    ax[2].imshow(
        np.abs(gradiente_y),
        cmap="gray",
        vmin=0,
        vmax=maximo_gradiente
    )
    ax[2].set_title("Gradiente Y")

    ax[3].imshow(magnitud, cmap="gray")
    ax[3].set_title("Magnitud del gradiente")

    for imagen in ax:
        imagen.axis("off")

    plt.tight_layout()

    # Deteccion de bordes mediante Laplaciana
    laplaciana = detectar_bordes_laplaciana(imagen_bordes)

    pasos_cero = detectar_pasos_por_cero(
        laplaciana,
        umbral=0.1
    )

    # Comparacion entre Sobel y Laplaciana
    fig, ax = plt.subplots(ncols=4, figsize=(16, 5))
    fig.suptitle("Comparacion de metodos de deteccion de bordes")

    ax[0].imshow(imagen_bordes, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Imagen original")

    ax[1].imshow(magnitud, cmap="gray")
    ax[1].set_title("Sobel")

    ax[2].imshow(np.abs(laplaciana), cmap="gray")
    ax[2].set_title("Respuesta laplaciana")

    ax[3].imshow(pasos_cero, cmap="gray", vmin=0, vmax=1)
    ax[3].set_title("Pasos por cero")

    for imagen in ax:
        imagen.axis("off")

    plt.tight_layout()

    # Mostrar todas las figuras
    plt.show()


if __name__ == "__main__":
    main()