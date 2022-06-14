from Prediction import Prediccion
import cv2
import numpy as np


def recortar(imagen, figura):
    img = imagen.copy()
    x, y, w, h = cv2.boundingRect(figura)

    # Verifico que el contorno no sea muy pequeño.
    if w > 128 and h > 128:
        # Creo una nueva imagen apartir de la copia
        new_img = img[y:y+h, x:x+w]

        # Hago la predicción con la imagen recortada
        clases = ["numero 1", "numero 2", "numero 3", "numero 4",
                  "numero 5", "numero 6", "numero 7", "carta 10", "carta 11", "carta 12"]
        ancho = 128
        alto = 128
        miModeloCNN = Prediccion("models/modeloA.h5", ancho, alto)

        claseResultado = miModeloCNN.predecir(new_img)
        print("La imagen cargada es ", clases[claseResultado])
    else:
        print("La imagen a recortar es muy pequeña.")


def sumarCartas(imagen, figuras):
    img = imagen.copy()

    suma = 0
    if len(figuras) == 4:
        # Se deben eliminar las cartas repetidas.
        figuras = figuras[1:-1]  # Elimino la primera y la última.

        x0, y0, w0, h0 = cv2.boundingRect(figuras[0])
        x1, y1, w1, h1 = cv2.boundingRect(figuras[1])

        img0 = img[y0:y0+h0, x0:x0+w0]
        img1 = img[y1:y1+h1, x1:x1+w1]

        # Hago las predicciones con los recortes
        cartas = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]

        ancho = alto = 128
        miModeloCNN = Prediccion("models/modeloA.h5", ancho, alto)

        index0 = miModeloCNN.predecir(img0)
        index1 = miModeloCNN.predecir(img1)

        suma = cartas[index0] + cartas[index1]
        print(f'Cartas: {cartas[index0]} & {cartas[index1]}')
    else:
        print(f"La cantidad de figuras no váida: {len(figuras)}")

    return suma


def calcularAreas(figuras):
    areas = []
    for figuraActual in figuras:
        areas.append(cv2.contourArea(figuraActual))
    return areas


def capturarImagen(cam, auto=0):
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
        k = cv2.waitKey(5) & 0xFF

        if k == 112:
            suma = sumarCartas(imagen, figuras)
            acumulado += suma
        if auto > 0:
            autoCont += 1
            if(autoCont >= auto):
                suma = sumarCartas(imagen, figuras)
                acumulado += suma
                autoCont = 0

        cv2.imshow("Imagen Procesada", imagen)

        # Capturar tecla ESC
        k = cv2.waitKey(5) & 0xFF
        if k == 27:
            break

    video.release()
    cv2.destroyAllWindows()


# Main()
cam = 1  # 0 Local & 1 DroidCam.
capturarImagen(cam)
