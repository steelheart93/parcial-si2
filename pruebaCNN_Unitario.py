
import cv2
from Prediction import Prediccion

clases = ["numero 1", "numero 2", "numero 3", "numero 4",
          "numero 5", "numero 6", "numero 7", "carta 10", "carta 11", "carta 12"]

ancho = alto = 128

miModeloCNN = Prediccion("models/modeloA.h5", ancho, alto)
imagen = cv2.imread("dataset/test/10/10_5.jpg")

claseResultado = miModeloCNN.predecir(imagen)
print("La imagen cargada es ", clases[claseResultado])

while True:
    cv2.imshow("imagen", imagen)
    k = cv2.waitKey(30) & 0xff
    if k == 27:
        break
cv2.destroyAllWindows()
