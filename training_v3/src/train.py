
from pathlib import Path
import random

import numpy as np
import tensorflow as tf

from model import build_model


SEED = 2026
EPOCHS = 150
BATCH_SIZE = 16
LEARNING_RATE = 1e-3

SPLIT_DIR = Path("training/processed/splits")
MODEL_DIR = Path("training/models")
LOG_DIR = Path("training/logs")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_split(name):
    path = SPLIT_DIR / f"{name}.npz"

    if not path.is_file():
        raise FileNotFoundError(f"Khong tim thay: {path}")

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        class_names = data["class_names"].astype(str)

    return X, y, class_names


def main():
    set_seed(SEED)

    X_train, y_train, class_names = load_split("train")
    X_val, y_val, val_classes = load_split("val")
    X_test, y_test, test_classes = load_split("test")

    if not (
        np.array_equal(class_names, val_classes)
        and np.array_equal(class_names, test_classes)
    ):
        raise ValueError("Thu tu class_names khong dong nhat.")

    if not all(np.isfinite(X).all() for X in (X_train, X_val, X_test)):
        raise ValueError("Du lieu chua NaN hoac Infinity.")

    if X_train.ndim != 3 or X_train.shape[1:] != (63, 13):
        raise ValueError(f"Kich thuoc MFCC khong hop le: {X_train.shape}")

    num_classes = len(class_names)

    if not all(
        np.all((y >= 0) & (y < num_classes))
        for y in (y_train, y_val, y_test)
    ):
        raise ValueError("Phat hien nhan nam ngoai pham vi.")

    # Chuan hoa theo thong ke cua tap train, tranh dung thong tin validation/test.
    mean = np.mean(X_train, axis=(0, 1), keepdims=True)
    std = np.std(X_train, axis=(0, 1), keepdims=True)
    std = np.maximum(std, 1e-6)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Them chieu channel cho CNN.
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    model = build_model(
        input_shape=(63, 13, 1),
        num_classes=num_classes,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    best_model_path = MODEL_DIR / "best_model.keras"
    final_model_path = MODEL_DIR / "final_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            min_delta=1e-4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(LOG_DIR / "training_history.csv")
        ),
    ]

    print("Class names:", class_names)
    print("Train:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)
    print("Train-only normalization enabled.")
    print("\nBat dau huan luyen DS-CNN...\n")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )

    # Danh gia test chi sau khi da chon checkpoint bang validation.
    best_model = tf.keras.models.load_model(best_model_path)

    test_loss, test_accuracy = best_model.evaluate(
        X_test,
        y_test,
        verbose=0,
    )

    best_model.save(final_model_path)

    # Luu thong ke chuan hoa de dung lai khi suy luan.
    np.savez(
        MODEL_DIR / "normalization.npz",
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        class_names=class_names,
    )

    print("\n===== KET QUA CUOI CUNG =====")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Best model: {best_model_path}")
    print(f"Final model: {final_model_path}")
    print(f"Normalization: {MODEL_DIR / 'normalization.npz'}")
    print(f"Training log: {LOG_DIR / 'training_history.csv'}")


if __name__ == "__main__":
    main()
