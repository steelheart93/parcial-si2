import DisableWarning

from keras.models import Sequential
from keras.layers import InputLayer, Conv2D, MaxPool2D, Reshape, Dense, Flatten


def get_model(trainX, trainy, cantSalidas, epocasEntrenamiento=30, pixeles=128, canales=1):
    # Definición del modelo
    model = Sequential()

    # Capa de entrada
    formaImagen = (pixeles, pixeles, canales)

    model.add(InputLayer(input_shape=((pixeles*pixeles), )))
    model.add(Reshape(formaImagen))

    # Capas convolucionales
    model.add(Conv2D(kernel_size=7, strides=3, filters=16,
                     padding="same", activation="relu", name="capa_1"))
    model.add(MaxPool2D(pool_size=3, strides=3))

    model.add(Conv2D(kernel_size=5, strides=2, filters=26,
                     padding="same", activation="relu", name="capa_2"))
    model.add(MaxPool2D(pool_size=2, strides=2))

    model.add(Conv2D(kernel_size=3, strides=1, filters=36,
                     padding="same", activation="relu", name="capa_3"))
    model.add(MaxPool2D(pool_size=1, strides=1))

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


def save_model(model):
    ruta = "models/modeloC.h5"
    model.save(ruta)

    # Informe de estructura de la red
    print("\n")
    model.summary()
