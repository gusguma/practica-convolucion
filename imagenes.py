from skimage import io, color
import matplotlib.pyplot as plt


def cargar_imagen(ruta):
    return io.imread(ruta)


def convertir_escala_grises(imagen):
    if imagen.ndim == 3:
        if imagen.shape[2] == 4:
            imagen = color.rgba2rgb(imagen)

        imagen = color.rgb2gray(imagen)

    return imagen


def mostrar_imagen(imagen, titulo):
    plt.figure()
    plt.imshow(imagen, cmap="gray")
    plt.title(titulo)
    plt.axis("off")
    plt.show()


def informacion_imagen(imagen):
    print("Dimensiones:", imagen.shape)
    print("Tipo de datos:", imagen.dtype)
    print("Valor minimo:", imagen.min())
    print("Valor maximo:", imagen.max())