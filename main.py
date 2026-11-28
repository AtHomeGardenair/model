import PIL
import tensorflow as tf

# Fetch a database of black and white photos with digits (0-9), each pixel has a value between 0 to 255 for the value
mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Code all values in the training AND test set to a float between 0 to 1
x_train, x_test = x_train / 255.0, x_test / 255.0

model = tf.keras.models.Sequential(
    [
        # Turn a grid of float values into a FLAT 1D Array/list
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        # Randomly assigns wheights to each value to bring it closer to the output; these wheights change somewhatrandomly based on the loss function
        # Relu disregards negative numbers and sets them to 0 (it's impossible for a image to have negative pixel value so that would just be wrong)
        tf.keras.layers.Dense(128, activation="relu"),
        # Randomly prune some of the data to avoid overtraining/overfitting on a specific pattern
        tf.keras.layers.Dropout(0.2),
        # Rank each possible guess (0-9) on how likely the AI thinks its correct
        tf.keras.layers.Dense(10),
    ]
)

# Go through the layers for the first image
predictions = model(x_train[:1]).numpy()

# Turn each ranking into a percentage relative to other values
tf.nn.softmax(predictions).numpy()

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Compare the predictions versus the actual value and rank how far each of them was
# Example: if the AI gave "3" a high probabiliity, and the answer was actually 1, the loss would be high, if it guessed 1 as high priority
loss_fn(y_train[:1], predictions).numpy()

# Compile the model
model.compile(optimizer="adam", loss=loss_fn, metrics=["accuracy"])

# Fit its guesses *against* y_train, which contains the correct answers, run the training 10 times
model.fit(x_train, y_train, epochs=10)

# Check how good the model performs on a seperate database from the one it was trained on
model.evaluate(x_test, y_test, verbose=2)
