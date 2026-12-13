import matplotlib.pyplot as plt

from imagenes import (
    cargar_imagen,
    convertir_escala_grises,
    informacion_imagen
)

from suavizado import suavizar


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

    # Comparacion de resultados
    fig, ax = plt.subplots(ncols=4, figsize=(16, 5))

    ax[0].imshow(imagen_ruidosa, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Imagen original")

    ax[1].imshow(suavizado3, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("Suavizado 3x3")

    ax[2].imshow(suavizado5, cmap="gray", vmin=0, vmax=1)
    ax[2].set_title("Suavizado 5x5")

    ax[3].imshow(suavizado7, cmap="gray", vmin=0, vmax=1)
    ax[3].set_title("Suavizado 7x7")

    for imagen in ax:
        imagen.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()