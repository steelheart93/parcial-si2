import modeloA
import modeloB
import modeloC

from time import time
from procesadorDatos import get_data

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report


def matriz_confusion(y_test, y_pred):
    print(confusion_matrix(y_test, y_pred))


def reporte_clasificacion(categories):
    tn = list(map(lambda c: f'Carta_{c}', categories))
    print(classification_report(y_test, y_pred, target_names=tn))


def obtener_metricas(x_test, y_test, y_pred):
    [loss, accuracy] = model.evaluate(x=x_test, y=y_test)

    precision = precision_score(y_test, y_pred, average='micro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='weighted')

    return accuracy, precision, recall, f1, loss


# Main()
categorias = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
trainX, trainy, testX, testy = get_data(categorias)

epochs = 3
model = modeloA.get_model(trainX, trainy, len(categorias), epochs)

start_time = time()
yhat_probs = model.predict(testX)
print("--- %s seconds ---" % (time() - start_time))

y_pred = np.argmax(yhat_probs, axis=1)
y_test = np.argmax(testy, axis=1)
# predict crisp classes for test set
# yhat_classes = (model.predict(testX) > 0.5).astype("int32")

# reduce to 1d array
yhat_classes = y_pred
testy = y_test
