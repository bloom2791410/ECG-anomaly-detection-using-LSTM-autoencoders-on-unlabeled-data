
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_autoencoder(input_shape=(150, 1)):
    """
    Build a 1D Convolutional Autoencoder
    for ECG heartbeat reconstruction.
    """

    inputs = layers.Input(shape=input_shape)

    # Encoder
    x = layers.Conv1D(
        32, kernel_size=3, activation="relu", padding="same"
    )(inputs)
    x = layers.MaxPooling1D(pool_size=2, padding="same")(x)

    x = layers.Conv1D(
        16, kernel_size=3, activation="relu", padding="same"
    )(x)
    encoded = layers.MaxPooling1D(
        pool_size=2, padding="same"
    )(x)

    # Decoder
    x = layers.Conv1D(
        16, kernel_size=3, activation="relu", padding="same"
    )(encoded)
    x = layers.UpSampling1D(size=2)(x)

    x = layers.Conv1D(
        32, kernel_size=3, activation="relu", padding="same"
    )(x)
    x = layers.UpSampling1D(size=2)(x)

    outputs = layers.Conv1D(
        1, kernel_size=3, activation="linear", padding="same"
    )(x)

    # Crop to the original sequence length (150 samples)
    outputs = layers.Cropping1D(
        cropping=(0, 2)
    )(outputs)

    return Model(inputs, outputs, name="ECG_Conv1D_Autoencoder")
