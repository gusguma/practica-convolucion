from imagenes import cargar_imagen, convertir_escala_grises, mostrar_imagen, informacion_imagen

def main():
    print("Practica 3 - Operacion de convolucion")

    # Imagen para suavizado
    imagen_ruidosa = cargar_imagen("gato_ruidoso.png")

    print("\nImagen ruidosa original:")
    informacion_imagen(imagen_ruidosa)

    imagen_ruidosa = convertir_escala_grises(imagen_ruidosa)

    print("\nImagen ruidosa en escala de grises:")
    informacion_imagen(imagen_ruidosa)

    mostrar_imagen(imagen_ruidosa, "Imagen ruidosa")

    # Imagen para deteccion de bordes
    imagen_bordes = cargar_imagen("monedas.jpg")

    print("\nImagen de monedas original:")
    informacion_imagen(imagen_bordes)

    imagen_bordes = convertir_escala_grises(imagen_bordes)

    print("\nImagen de monedas en escala de grises:")
    informacion_imagen(imagen_bordes)

    mostrar_imagen(imagen_bordes, "Imagen de monedas")


if __name__ == "__main__":
    main()