
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_autoencoder(input_shape=(150, 1)):
    """
    Build a 1D Convolutional Autoencoder for ECG heartbeat
    reconstruction and reconstruction-based anomaly detection.

    Architecture:
        Input:       150 x 1
        Encoder:
            Conv1D:  32 filters, kernel_size=7
            BatchNormalization
            MaxPooling1D: pool_size=2
            Conv1D:  16 filters, kernel_size=5
            BatchNormalization
            MaxPooling1D: pool_size=2

        Bottleneck:  38 x 16

        Decoder:
            UpSampling1D: size=2
            Conv1D:  32 filters, kernel_size=7
            UpSampling1D: size=2
            Conv1D:  1 filter, kernel_size=5
            Cropping1D: 152 -> 150
    """

    inputs = layers.Input(shape=input_shape, name="ecg_input")

    # =========================
    # Encoder
    # =========================

    x = layers.Conv1D(
        filters=32,
        kernel_size=7,
        strides=1,
        padding="same",
        activation="relu",
        name="encoder_conv1"
    )(inputs)

    x = layers.BatchNormalization(
        name="encoder_bn1"
    )(x)

    x = layers.MaxPooling1D(
        pool_size=2,
        strides=2,
        padding="same",
        name="encoder_pool1"
    )(x)

    x = layers.Conv1D(
        filters=16,
        kernel_size=5,
        strides=1,
        padding="same",
        activation="relu",
        name="encoder_conv2"
    )(x)

    x = layers.BatchNormalization(
        name="encoder_bn2"
    )(x)

    encoded = layers.MaxPooling1D(
        pool_size=2,
        strides=2,
        padding="same",
        name="bottleneck"
    )(x)

    # =========================
    # Decoder
    # =========================

    x = layers.UpSampling1D(
        size=2,
        name="decoder_upsampling1"
    )(encoded)

    x = layers.Conv1D(
        filters=32,
        kernel_size=7,
        strides=1,
        padding="same",
        activation="relu",
        name="decoder_conv1"
    )(x)

    x = layers.UpSampling1D(
        size=2,
        name="decoder_upsampling2"
    )(x)

    x = layers.Conv1D(
        filters=1,
        kernel_size=5,
        strides=1,
        padding="same",
        activation="linear",
        name="decoder_output"
    )(x)

    # Crop output from 152 samples to 150 samples
    outputs = layers.Cropping1D(
        cropping=(1, 1),
        name="output_cropping"
    )(x)

    return Model(
        inputs=inputs,
        outputs=outputs,
        name="ECG_Conv1D_Autoencoder"
    )


if __name__ == "__main__":
    model = build_autoencoder()

    model.summary()

    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", model.count_params())
