import modeloA
import modeloB
import modeloC

from time import time
from procesadorDatos import get_data

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report


def matriz_confusion(y_test, y_pred):
    print(confusion_matrix(y_test, y_pred))


def reporte_clasificacion(categories, y_test, y_pred):
    tn = list(map(lambda c: f'Carta_{c}', categories))
    print(classification_report(y_test, y_pred, target_names=tn))


def obtener_metricas(model, testX, testy, y_test, y_pred):
    [loss, accuracy] = model.evaluate(x=testX, y=testy)

    precision = precision_score(y_test, y_pred, average='micro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='weighted')

    return accuracy, precision, recall, f1, loss


def tiempo_prediccion(model, testX, testy):
    start_time = time()
    print("\nmodel.predict()")
    predy = model.predict(testX)
    seconds_time = time() - start_time

    y_test = np.argmax(testy, axis=1)
    y_pred = np.argmax(predy, axis=1)

    return y_test, y_pred, seconds_time


# Main()
categorias = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
trainX, trainy, testX, testy = get_data(categorias)

epochs = 3
model = modeloA.get_model(trainX, trainy, len(categorias), epochs)

y_test, y_pred, s_time = tiempo_prediccion(model, testX, testy)

reporte_clasificacion(categorias, y_test, y_pred)
matriz_confusion(y_test, y_pred)
print(obtener_metricas(model, testX, testy, y_test, y_pred))
