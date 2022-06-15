import cv2
import numpy as np

from Prediction import Prediccion


def pruebaUnitaria(categoria, id, modelo):
    categorias = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
    categorias = list(map(lambda c: f'Carta {c}', categorias))

    ancho = alto = 128
    miModeloCNN = Prediccion(f"models/{modelo}.h5", ancho, alto)

    imagen = cv2.imread(f"dataset/test/{categoria}/{categoria}_{id}.jpg")
    resultado = miModeloCNN.predecir(imagen)

    print("La imagen cargada es:", categorias[resultado])

    while True:
        cv2.imshow("Imagen de Prueba", imagen)
        k = cv2.waitKey(30) & 0xff
        if k == 27:
            break
    cv2.destroyAllWindows()


def sumarCartas(imagen, figuras, modelo):
    img = imagen.copy()
    cartas = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]

    ancho = alto = 128
    miModeloCNN = Prediccion(f"models/{modelo}.h5", ancho, alto)

    suma = 0
    if len(figuras) == 4:
        # Se deben eliminar las cartas repetidas.
        figuras = figuras[1:-1]  # Elimino la primera y la última.

        x0, y0, w0, h0 = cv2.boundingRect(figuras[0])
        x1, y1, w1, h1 = cv2.boundingRect(figuras[1])

        img0 = img[y0:y0+h0, x0:x0+w0]
        img1 = img[y1:y1+h1, x1:x1+w1]

        # Hago las predicciones con los recortes
        index0 = miModeloCNN.predecir(img0)
        index1 = miModeloCNN.predecir(img1)

        suma = cartas[index0] + cartas[index1]
        print(f'Cartas: {cartas[index0]} & {cartas[index1]}')
    elif len(figuras) == 2:
        figuras.pop()
        x0, y0, w0, h0 = cv2.boundingRect(figuras[0])
        img0 = img[y0:y0+h0, x0:x0+w0]
        index0 = miModeloCNN.predecir(img0)
        suma = cartas[index0]
        print(f'Carta: {cartas[index0]}')
    else:
        print(f"La cantidad de figuras no permitida: {len(figuras)}")

    return suma


def calcularAreas(figuras):
    areas = []
    for figuraActual in figuras:
        areas.append(cv2.contourArea(figuraActual))
    return areas


def capturarImagen(cam, modelo, auto=0):
    suma = 0
    acumulado = 0

    autoCont = 0
    video = cv2.VideoCapture(cam)

    while True:
        _, imagen = video.read()

        # Obtener la imagen en color gris.
        gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

        # Bordear la imagen con los factores, min & max.
        min = 200
        max = 250
        edged = cv2.Canny(gray, min, max)

        # Dilatar imagen con un factor, size.
        size = 2
        kernel = np.ones((size, size), np.uint8)
        dilated = cv2.dilate(edged, kernel)

        # Detección de las figuras o contornos.
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Ignorar contornos pequeños, factor de areaMin.
        areaMin = 2500
        areas = calcularAreas(contours)

        # Mostrar info
        mensaje = "La suma es " + str(suma)
        cv2.putText(imagen, mensaje, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1, cv2.LINE_AA)

        mensaje = "Acumulado " + str(acumulado)
        cv2.putText(imagen, mensaje, (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1, cv2.LINE_AA)

        i = 0
        figuras = []
        for figura in contours:
            if areas[i] >= areaMin:
                # Busco figuras con 4 vertices, cartas.
                vertices = cv2.approxPolyDP(
                    figura, 0.05*cv2.arcLength(figura, True), True)

                # Las figuras se duplican por eso el 4.
                if len(vertices) == 4 and len(figuras) < 4:
                    cv2.drawContours(imagen, [figura], 0, (0, 0, 255), 2)
                    figuras.append(figura)
            i = i+1

        # Capturar tecla "p"
        k = cv2.waitKey(10) & 0xFF

        if k == 112:
            suma = sumarCartas(imagen, figuras, modelo)
            acumulado += suma
        if auto > 0:
            autoCont += 1
            if(autoCont >= auto):
                suma = sumarCartas(imagen, figuras, modelo)
                acumulado += suma
                autoCont = 0

        cv2.imshow("Imagen Procesada", imagen)

        # Capturar tecla ESC & SPACE
        k = cv2.waitKey(5) & 0xFF
        if k == 27:
            break
        elif k == 32:
            acumulado = 0

    video.release()
    cv2.destroyAllWindows()


# Main()
cam = 1  # 0 Local & 1 DroidCam.
capturarImagen(cam, "modeloC")

# pruebaUnitaria(10, 5, "modeloC")
