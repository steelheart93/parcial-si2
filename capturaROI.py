import os
import winsound

import cv2
import numpy as np


import utils.transport
import utils.session
def recortar(subcarpeta, imagen, figura, num, id):
    img = imagen.copy()
    x, y, w, h = cv2.boundingRect(figura)

    # Verifico que el contorno no sea muy pequeño.
    if w > 128 and h > 128:
        # Creo una nueva imagen apartir de la copia
        new_img = img[y:y+h, x:x+w]

        # Guardo la imagen recortada
        ruta = f'dataset/{subcarpeta}/{num}'
        os.makedirs(ruta, exist_ok=True)

        ruta += f'/{num}_{id}.jpg'
        if os.path.exists(ruta):
            print("El archivo existe.")
            exit()

        cv2.imwrite(ruta, new_img)
        print(ruta)
    else:
        print("La imagen a recortar es muy pequeña.")


def calcularAreas(figuras):
    areas = []
    for figuraActual in figuras:
        areas.append(cv2.contourArea(figuraActual))
    return areas


def capturarImagen(cam, num, train, auto):
    cont = 0  # Contador de captura automatica.
    id = 1  # Contador de capturas.
    video = cv2.VideoCapture(cam)
    subcarpeta = "train" if train else "test"
    limite = 80 if train else 40
    beep = False  # Bandera de alerta.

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

        # Mostrar imagen.
        # cv2.imshow("Bordeada y Dilatada", dilated)

        # Detección de las figuras o contornos.
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Ignorar contornos pequeños, factor de areaMin.
        areaMin = 2500
        areas = calcularAreas(contours)

        i = 0  # Recorrer contornos.
        for figura in contours:
            if areas[i] >= areaMin:
                # Coordenadas vértices.
                vertices = cv2.approxPolyDP(
                    figura, 0.05*cv2.arcLength(figura, True), True)

                if len(vertices) == 4:
                    # mensaje = "Tiene 4 vertices."
                    # cv2.putText(imagen, mensaje, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

                    # Dibujar contorno cuadrado o rectangular.
                    cv2.drawContours(imagen, [figura], 0, (0, 0, 255), 2)

                    # Capturar tecla "c"
                    k = cv2.waitKey(5) & 0xFF
                    if k == 99:
                        recortar(subcarpeta, imagen, figura, num, id)
                        id += 1

                    if auto > 0:
                        cont += 1
                        if(cont >= auto):
                            recortar(subcarpeta, imagen, figura, num, id)
                            id += 1
                            cont = 0

                            # Garantizar que alerte sólo una vez.
                            if id % 10 == 0:
                                beep = True

            i = i+1
        cv2.imshow("Imagen Procesada", imagen)

        # Capturar tecla ESC
        k = cv2.waitKey(5) & 0xFF
        if k == 27 or id > limite:
            break
        elif id % 10 == 0 and beep:
            f = d = 500  # Frequency (Hz) & Duration (ms)
            beep = False
            winsound.Beep(f, d)

    video.release()
    cv2.destroyAllWindows()


# Main()
num = 12  # Número de imagen.

cam = 1  # 0 Local & 1 DroidCam.
train = 0  # 0 Test & 1 Train.
auto = 50  # Velocidad de captura automática.
capturarImagen(cam, num, train, auto)
