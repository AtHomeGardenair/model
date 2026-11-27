import tensorflow as tf
import numpy as np
from PIL import Image
import tensorflow_datasets as tfds
import pathlib

dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
archive = tf.keras.utils.get_file(origin=dataset_url,extract=True)
data_dir = pathlib.Path(archive) / 'flower_photos'

# mnist = tf.keras.datasets.mnist

# (x_train,y_train), (x_test, y_test) = mnist.load_data()

# x_train,x_test = x_train/255.0,x_test/255.0


# model = tf.keras.Sequential([
#     tf.keras.layers.Flatten(input_shape=(28,28)),
#     tf.keras.layers.Dense(128,activation='relu'),
#     tf.keras.layers.Dropout(0.2),
#     tf.keras.layers.Dense(10)
# ])

# predictions = model(x_train[:1]).numpy()
# print(predictions)
# probabilities = tf.nn.softmax(predictions).numpy()
# print(probabilities)

# loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# print(loss_fn(y_train[:1],predictions).numpy())

# model.compile(
#     optimizer="adam",
#     loss=loss_fn,
#     metrics=["accuracy"]
# )

# model.fit(x_train,y_train, epochs=10)
# model.evaluate(x_test,y_test, verbose=2)
