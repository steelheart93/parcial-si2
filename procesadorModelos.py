import modeloA
import modeloB
import modeloC

from time import time
from procesadorDatos import get_data

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report


def matriz_confusion(y_test, y_pred, label):
    print(f"\nconfusion_matrix({label})")
    print(confusion_matrix(y_test, y_pred))


def reporte_clasificacion(categories, y_test, y_pred, label):
    print(f"\nreporte_clasificacion({label})")
    tn = list(map(lambda c: f'Carta_{c}', categories))
    print(classification_report(y_test, y_pred, target_names=tn))


def obtener_metricas(model, testX, testy, y_test, y_pred):
    [loss, accuracy] = model.evaluate(x=testX, y=testy, verbose=0)

    precision = precision_score(y_test, y_pred, average='micro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='weighted')

    return accuracy, precision, recall, f1, loss


def tiempo_prediccion(model, testX, testy):
    start_time = time()

    print("\nmodel.predict()")
    predy = model.predict(testX)
    print("\n")

    seconds_time = time() - start_time

    y_test = np.argmax(testy, axis=1)
    y_pred = np.argmax(predy, axis=1)

    return y_test, y_pred, seconds_time


def imprimir_tabla(n_model, label, model, testX, testy, y_test, y_pred, epochs, s_time, first=False):
    accuracy, precision, recall, f1, loss = obtener_metricas(
        model, testX, testy, y_test, y_pred)

    if(first):
        print(f"\n#\tNombre modelo\t\tAccuracy\tPrecision\tRecall\t\tF1 Score\tLoss\t\tÉpocas de entrenamiento\t\tTiempo de respuesta")

    print(f"{n_model}\t{label}\t\t\t{round(accuracy, 4)}\t\t{round(precision, 4)}\t\t{round(recall, 4)}\t\t{round(f1, 4)}\t\t{round(loss, 4)}\t\t{epochs}\t\t\t\t{round(s_time, 4)}")


# Main()
categorias = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
trainX, trainy, testX, testy = get_data(categorias)

# modeloA
epochsA = 15
modelA = modeloA.get_model(trainX, trainy, len(categorias), epochsA)
y_testA, y_predA, s_timeA = tiempo_prediccion(modelA, testX, testy)

# modeloB
epochsB = 30
modelB = modeloB.get_model(trainX, trainy, len(categorias), epochsB)
y_testB, y_predB, s_timeB = tiempo_prediccion(modelB, testX, testy)

# modeloC
epochsC = 45
modelC = modeloC.get_model(trainX, trainy, len(categorias), epochsC)
y_testC, y_predC, s_timeC = tiempo_prediccion(modelC, testX, testy)

# Matrices
matriz_confusion(y_testA, y_predA, "modeloA")
matriz_confusion(y_testB, y_predB, "modeloB")
matriz_confusion(y_testC, y_predC, "modeloC")

# Tabla de modelos
imprimir_tabla(1, "modeloA", modelA, testX, testy,
               y_testA, y_predA, epochsA, s_timeA, True)
imprimir_tabla(2, "modeloB", modelB, testX, testy,
               y_testB, y_predB, epochsB, s_timeB)
imprimir_tabla(3, "modeloC", modelC, testX, testy,
               y_testC, y_predC, epochsC, s_timeC)

# Reportes
reporte_clasificacion(categorias, y_testA, y_predA, "modeloA")
reporte_clasificacion(categorias, y_testB, y_predB, "modeloB")
reporte_clasificacion(categorias, y_testC, y_predC, "modeloC")

# Guardar modelos
modeloA.save_model(modelA)
modeloB.save_model(modelB)
modeloC.save_model(modelC)
