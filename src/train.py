
import os
import numpy as np
import tensorflow as tf

from model import build_autoencoder


def train_autoencoder(
    X_train,
    X_val,
    epochs=150,
    batch_size=512,
    patience=3,
    learning_rate=0.001,
    save_path="models/best_autoencoder.keras"
):
    """
    Train a Conv1D Autoencoder for ECG heartbeat reconstruction.

    Parameters
    ----------
    X_train : Training heartbeat segments, shape (N, 150, 1)
    X_val : Validation heartbeat segments, shape (N, 150, 1)
    epochs : Maximum number of training epochs
    batch_size : Training batch size
    patience : Early stopping patience
    learning_rate : Adam learning rate
    save_path : Path to save the trained model

    Returns
    -------
    model : Trained Keras model
    history : Training history
    """

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    # Validate input dimensions
    if X_train.ndim != 3 or X_train.shape[1:] != (150, 1):
        raise ValueError("X_train must have shape (N, 150, 1).")

    if X_val.ndim != 3 or X_val.shape[1:] != (150, 1):
        raise ValueError("X_val must have shape (N, 150, 1).")

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training and validation data cannot be empty.")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("X_train contains invalid values.")

    if not np.all(np.isfinite(X_val)):
        raise ValueError("X_val contains invalid values.")

    # Build model
    model = build_autoencoder(input_shape=(150, 1))

    # Compile model
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="mse"
    )

    # Create output directory
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    # Early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    # Save best model
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=save_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # Train autoencoder
    history = model.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[
            early_stopping,
            model_checkpoint
        ],
        verbose=1
    )

    return model, history


if __name__ == "__main__":
    print("ECG Conv1D Autoencoder training module.")
    print("Prepare X_train and X_val before calling train_autoencoder().")
