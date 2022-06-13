import DisableWarning
import tensorflow as tf
import procesadorImagenes as pImg

import keras
from keras.models import Sequential
from keras.layers import InputLayer, Conv2D, MaxPool2D, Reshape, Dense, Flatten


# Main()
ancho = alto = 128
pixeles = ancho * alto

# Imagen RGB -->3
numeroCanales = 1
formaImagen = (ancho, alto, numeroCanales)

# Cargar las imágenes
categorias = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
imagenes, probabilidades = pImg.cargarDatos(True, categorias, ancho, alto)

# Generar modelo
model = Sequential()

# Capa entrada
model.add(InputLayer(input_shape=(pixeles,)))
model.add(Reshape(formaImagen))

# Capas Ocultas
# Capas convolucionales
model.add(Conv2D(kernel_size=5, strides=2, filters=16,
          padding="same", activation="relu", name="capa_1"))
model.add(MaxPool2D(pool_size=2, strides=2))

model.add(Conv2D(kernel_size=3, strides=1, filters=36,
          padding="same", activation="relu", name="capa_2"))
model.add(MaxPool2D(pool_size=2, strides=2))

model.add(Conv2D(kernel_size=3, strides=1, filters=36,
          padding="same", activation="relu", name="capa_3"))
model.add(MaxPool2D(pool_size=1, strides=1))

# Aplanamiento
model.add(Flatten())
model.add(Dense(128, activation="relu"))

# Capa de salida
model.add(Dense(len(categorias), activation="softmax"))

# Traducir de keras a tensorflow
model.compile(optimizer="adam", loss="categorical_crossentropy",
              metrics=["accuracy"])
# Entrenamiento
model.fit(x=imagenes, y=probabilidades, epochs=30, batch_size=60)

# Prueba del modelo
imagenesPrueba, probabilidadesPrueba = pImg.cargarDatos(
    False, categorias, ancho, alto)

resultados = model.evaluate(x=imagenesPrueba, y=probabilidadesPrueba)
print("Accuracy=", resultados[1])

# Guardar modelo
ruta = "models/modeloC.h5"
model.save(ruta)

# Informe de estructura de la red
model.summary()
