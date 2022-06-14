import DisableWarning
import numpy as np
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from keras.models import Sequential
from keras.layers import InputLayer, Conv2D, MaxPool2D, Reshape, Dense, Flatten
import procesadorImagenes as pImg

# generate and prepare the dataset


def get_data(categorias, pixeles=128):
    ancho = alto = pixeles

    trainX, trainy = pImg.cargarDatos(True, categorias, ancho, alto)
    testX, testy = pImg.cargarDatos(False, categorias, ancho, alto)

    return trainX, trainy, testX, testy


# define and fit the model
def get_model(trainX, trainy, cantSalidas, epocasEntrenamiento, pixeles=128, canales=1):
    # Definición del modelo
    model = Sequential()

    # Capa de entrada
    formaImagen = (pixeles, pixeles, canales)

    model.add(InputLayer(input_shape=((pixeles*pixeles), )))
    model.add(Reshape(formaImagen))

    # Capas convolucionales
    model.add(Conv2D(kernel_size=5, strides=2, filters=16,
                     padding="same", activation="relu", name="capa_1"))
    model.add(MaxPool2D(pool_size=2, strides=2))

    model.add(Conv2D(kernel_size=3, strides=1, filters=36,
                     padding="same", activation="relu", name="capa_2"))
    model.add(MaxPool2D(pool_size=2, strides=2))

    # Aplanamiento
    model.add(Flatten())
    model.add(Dense(128, activation="relu"))

    # Capa de salida
    model.add(Dense(cantSalidas, activation="softmax"))

    # Traducir de keras a tensorflow
    model.compile(optimizer="adam", loss="categorical_crossentropy",
                            metrics=["accuracy"])

    # Entrenamiento
    model.fit(x=trainX, y=trainy, epochs=epocasEntrenamiento, batch_size=60)
    return model


# generate data
categories = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
trainX, trainy, testX, testy = get_data(categories)

# fit model
model = get_model(trainX, trainy, len(categories), 30)

# predict probabilities for test set
yhat_probs = model.predict(testX, verbose=0)
y_pred = np.argmax(yhat_probs, axis=1)
y_test = np.argmax(testy, axis=1)
# predict crisp classes for test set
# yhat_classes = (model.predict(testX) > 0.5).astype("int32")

# reduce to 1d array
yhat_classes = y_pred
testy = y_test

# accuracy: (tp + tn) / (p + n)
accuracy = accuracy_score(testy, yhat_classes)
print('Accuracy: %f' % accuracy)
# precision tp / (tp + fp)
precision = precision_score(testy, yhat_classes, average='micro')
print('Precision: %f' % precision)
# recall: tp / (tp + fn)
recall = recall_score(testy, yhat_classes, average='macro')
print('Recall: %f' % recall)
# f1: 2 tp / (2 tp + fp + fn)
f1 = f1_score(testy, yhat_classes, average='weighted')
print('F1 score: %f' % f1)


# confusion matrix
matrix = confusion_matrix(y_test, y_pred)
print(matrix)


print('Classification Report')
# tnList = list(map(lambda c: f'Carta_{c}', categories))
# print(classification_report(testy, y_pred, target_names=tnList))
print(log_loss(y_test, yhat_probs))
