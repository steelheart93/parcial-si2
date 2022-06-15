import cv2
import numpy as np


# Sirve para mostrar una imagen en cierto periodo de tiempo
def mostrarImagen(imagen, time=25):
    for i in range(time):
        cv2.imshow("Mostrando Imagen", imagen)
        k = cv2.waitKey(30) & 0xff
        if k == 27:
            break
    cv2.destroyAllWindows()


# Carga los datos de entrenamiento y pruebas
def cargarDatos(train, categorias, ancho, alto):
    subcarpeta = "train" if train else "test"
    limite = 80 if train else 40

    imagenesCargadas = []
    valorEsperado = []
    for categoria in categorias:
        for id in range(1, limite + 1):
            ruta = f'dataset/{subcarpeta}/{categoria}/{categoria}_{id}.jpg'
            # print(ruta)

            imagen = cv2.imread(ruta)
            imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
            imagen = cv2.resize(imagen, (ancho, alto))
            # mostrarImagen(imagen)

            imagen = imagen.flatten()
            imagen = imagen / 255
            imagenesCargadas.append(imagen)

            probabilidades = np.zeros(len(categorias))
            probabilidades[categorias.index(categoria)] = 1
            valorEsperado.append(probabilidades)

    imagenesEntrenamiento = np.array(imagenesCargadas)
    valoresEsperados = np.array(valorEsperado)

    return imagenesEntrenamiento, valoresEsperados


def get_data(categorias, pixeles=128):
    ancho = alto = pixeles

    trainX, trainy = cargarDatos(True, categorias, ancho, alto)
    testX, testy = cargarDatos(False, categorias, ancho, alto)

    return trainX, trainy, testX, testy
