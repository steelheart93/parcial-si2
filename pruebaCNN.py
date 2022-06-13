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

        # new_img=cv2.imread("dataset/test/5/5_4.jpg")
        claseResultado = miModeloCNN.predecir(new_img)
        print("La imagen cargada es ", clases[claseResultado])
    else:
        print("La imagen a recortar es muy pequeña.")


def calcularAreas(figuras):
    areas = []
    for figuraActual in figuras:
        areas.append(cv2.contourArea(figuraActual))
    return areas


def capturarImagen(cam):
    cont = 0
    auto = 50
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

                    # Capturar tecla "0"
                    k = cv2.waitKey(5) & 0xFF
                    if k == 112:
                        recortar(imagen, figura)
                    if auto > 0:
                        cont += 1
                        if(cont >= auto):
                            recortar(imagen, figura)
                            cont = 0
            i = i+1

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
