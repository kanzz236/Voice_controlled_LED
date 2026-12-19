from pathlib import Path
import os
import csv
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

import tensorflow as tf


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT / "training" / "processed" / "mfcc_dataset.npz"
)

TEST_PATH = (
    PROJECT_ROOT / "training" / "processed" / "splits" / "test.npz"
)

NORMALIZATION_PATH = (
    PROJECT_ROOT / "training" / "models" / "normalization.npz"
)

MODEL_PATH = (
    PROJECT_ROOT / "training" / "models" / "best_model.keras"
)

HISTORY_PATH = (
    PROJECT_ROOT / "training" / "logs" / "training_history.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "training" / "evaluation"

EPSILON = 1e-8


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Khong tim thay file:\n{path}"
        )


def to_text(value):
    """Convert NumPy strings/bytes to ordinary Python strings."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")

    return str(value)


# ============================================================
# 3. LOAD DATASET AND TEST SPLIT
# ============================================================

def load_test_data():
    print_section("DOC DU LIEU TEST")

    require_file(DATASET_PATH)
    require_file(TEST_PATH)

    with np.load(DATASET_PATH, allow_pickle=True) as data:
        dataset_X = np.asarray(data["X"], dtype=np.float32)
        dataset_paths = [
            to_text(p) for p in data["file_paths"]
        ]

        dataset_classes = [
            to_text(c) for c in data["class_names"]
        ]

    with np.load(TEST_PATH, allow_pickle=True) as data:
        X_test = np.asarray(data["X"], dtype=np.float32)
        y_test = np.asarray(data["y"], dtype=np.int64)
        test_classes = [
            to_text(c) for c in data["class_names"]
        ]

        indices = (
            np.asarray(data["indices"], dtype=np.int64)
            if "indices" in data.files
            else None
        )

    if indices is None:
        raise ValueError(
            "test.npz khong co khoa 'indices'. "
            "Khong the doi chieu chinh xac file WAV voi dataset goc."
        )

    if len(X_test) != len(y_test):
        raise ValueError("So mau X_test va y_test khong bang nhau.")

    if len(indices) != len(y_test):
        raise ValueError("So indices khong khop so mau test.")

    if np.any(indices < 0) or np.any(indices >= len(dataset_paths)):
        raise ValueError(
            "Co indices nam ngoai pham vi dataset goc."
        )

    if dataset_classes != test_classes:
        raise ValueError(
            "Thu tu class_names trong dataset goc va test split khac nhau.\n"
            f"Dataset: {dataset_classes}\n"
            f"Test:    {test_classes}"
        )

    if X_test.ndim != 3:
        raise ValueError(
            f"X_test can co shape (N, time, MFCC), nhung nhan duoc "
            f"{X_test.shape}"
        )

    if not np.all(np.isfinite(X_test)):
        raise ValueError("X_test co NaN hoac Inf.")

    if np.any(y_test < 0) or np.any(y_test >= len(test_classes)):
        raise ValueError("Nhan y_test nam ngoai pham vi class_names.")

    test_paths = [dataset_paths[i] for i in indices]

    print(f"So mau dataset goc: {len(dataset_X)}")
    print(f"So mau test:        {len(X_test)}")
    print(f"Kich thuoc X_test:  {X_test.shape}")
    print(f"Class:              {test_classes}")
    print(f"Indices:             {len(indices)} mau")
    print(f"Co file_paths:       {len(test_paths)} mau")

    print("\nPhan bo nhan test:")
    for class_id, class_name in enumerate(test_classes):
        count = int(np.sum(y_test == class_id))
        print(f"  {class_name:12s}: {count}")

    return X_test, y_test, test_classes, test_paths, indices


# ============================================================
# 4. RESOLVE WAV PATHS
# ============================================================

def build_wav_index():
    """
    Search for WAV files in likely dataset directories.

    Avoid searching inside venv, model outputs and other large
    generated directories.
    """
    print_section("TIM FILE WAV GOC")

    excluded = {
        "venv",
        ".venv",
        ".git",
        "__pycache__",
        "node_modules",
        ".idea",
        "models",
        "logs",
        "evaluation",
    }

    wav_index = {}

    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [
            d for d in dirs
            if d not in excluded
        ]

        for filename in files:
            if filename.lower().endswith(".wav"):
                full_path = Path(root) / filename
                wav_index.setdefault(
                    filename.casefold(), []
                ).append(full_path)

    print(f"So ten WAV tim thay: {len(wav_index)} ten file duy nhat")
    return wav_index


def resolve_wav_paths(raw_paths):
    """
    First try the saved path. If unavailable, try locating the
    same filename in the project directory tree.
    """
    wav_index = build_wav_index()

    resolved = []
    missing = []
    ambiguous = []

    for raw_path in raw_paths:
        raw_path = raw_path.strip().strip('"')
        candidate = Path(raw_path)

        # 1. Absolute path or path relative to current project.
        if candidate.is_file():
            resolved.append(str(candidate.resolve()))
            continue

        if not candidate.is_absolute():
            project_candidate = PROJECT_ROOT / candidate
            if project_candidate.is_file():
                resolved.append(str(project_candidate.resolve()))
                continue

        # 2. Recover by basename.
        matches = wav_index.get(candidate.name.casefold(), [])

        if len(matches) == 1:
            resolved.append(str(matches[0].resolve()))

        elif len(matches) > 1:
            # Same filename exists in multiple locations.
            # Prefer a candidate whose parent folder matches the label.
            parent_name = candidate.parent.name.casefold()

            preferred = [
                p for p in matches
                if p.parent.name.casefold() == parent_name
            ]

            if len(preferred) == 1:
                resolved.append(str(preferred[0].resolve()))
            else:
                resolved.append("")
                ambiguous.append((raw_path, matches))

        else:
            resolved.append("")
            missing.append(raw_path)

    if missing:
        print("\nCANH BAO: Khong tim thay cac file WAV sau:")
        for path in missing:
            print(f"  - {path}")

    if ambiguous:
        print(
            "\nCANH BAO: Co ten WAV trung nhau, "
            "khong the xac dinh duy nhat:"
        )
        for raw_path, matches in ambiguous:
            print(f"  - Metadata: {raw_path}")
            for match in matches:
                print(f"      {match}")

    found_count = sum(bool(p) for p in resolved)
    print(
        f"\nTim thay {found_count}/{len(raw_paths)} "
        "file WAV test."
    )

    return resolved


# ============================================================
# 5. LOAD NORMALIZATION PARAMETERS
# ============================================================

def load_normalization():
    print_section("DOC THAM SO CHUAN HOA")

    require_file(NORMALIZATION_PATH)

    with np.load(NORMALIZATION_PATH, allow_pickle=False) as data:
        keys = list(data.files)
        print("Normalization keys:", keys)

        mean_candidates = [
            "mean",
            "X_mean",
            "train_mean",
            "feature_mean",
        ]

        std_candidates = [
            "std",
            "X_std",
            "train_std",
            "feature_std",
        ]

        mean_key = next(
            (key for key in mean_candidates if key in data.files),
            None,
        )
        std_key = next(
            (key for key in std_candidates if key in data.files),
            None,
        )

        if mean_key is None or std_key is None:
            raise KeyError(
                "Khong tim thay cap mean/std trong normalization.npz.\n"
                f"Cac keys hien co: {keys}\n"
                "Can doi chieu voi cach train.py luu tham so."
            )

        mean = np.asarray(data[mean_key], dtype=np.float32)
        std = np.asarray(data[std_key], dtype=np.float32)

    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Mean/std chua NaN hoac Inf.")

    if np.any(std < 0):
        raise ValueError("Std co gia tri am, can kiem tra file.")

    std = np.where(std < EPSILON, 1.0, std)

    print(f"Mean key: {mean_key}, shape={mean.shape}")
    print(f"Std key:  {std_key}, shape={std.shape}")

    return mean, std


def normalize_features(X, mean, std):
    try:
        X_normalized = (X - mean) / std
    except ValueError as exc:
        raise ValueError(
            "Shape mean/std khong tuong thich voi X_test.\n"
            f"X_test={X.shape}, mean={mean.shape}, std={std.shape}\n"
            "Can kiem tra cach chuan hoa trong train.py."
        ) from exc

    X_normalized = np.asarray(X_normalized, dtype=np.float32)

    if not np.all(np.isfinite(X_normalized)):
        raise ValueError("Du lieu sau chuan hoa co NaN hoac Inf.")

    return X_normalized


# ============================================================
# 6. LOAD MODEL AND PREDICT
# ============================================================

def load_model():
    print_section("LOAD MODEL")

    require_file(MODEL_PATH)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    print(f"Model da load: {MODEL_PATH}")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    return model


def prepare_model_input(model, X):
    """
    Convert MFCC input to the shape expected by the saved model.
    Usually (N, 63, 13) -> (N, 63, 13, 1).
    """
    input_shape = model.input_shape

    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError(
                "Model co nhieu input. Script nay chi ho tro model 1 input."
            )
        input_shape = input_shape[0]

    if len(input_shape) == 4 and X.ndim == 3:
        X = X[..., np.newaxis]

    elif len(input_shape) == 3 and X.ndim == 4:
        if X.shape[-1] == 1:
            X = X[..., 0]

    expected_dims = len(input_shape)

    if X.ndim != expected_dims:
        raise ValueError(
            f"Input model can {expected_dims} chieu, "
            f"nhung X co shape {X.shape}"
        )

    for axis in range(1, expected_dims):
        expected = input_shape[axis]
        actual = X.shape[axis]

        if expected is not None and expected != actual:
            raise ValueError(
                f"Input model khong khop tai axis {axis}: "
                f"model={expected}, data={actual}"
            )

    return np.asarray(X, dtype=np.float32)


def predict_model(model, X, y_true, class_names):
    print_section("DU DOAN VA DANH GIA")

    X_input = prepare_model_input(model, X)

    print(f"Kich thuoc input model: {X_input.shape}")

    probabilities = model.predict(
        X_input,
        batch_size=32,
        verbose=0,
    )

    probabilities = np.asarray(probabilities)

    if probabilities.ndim != 2:
        raise ValueError(
            f"Model can output ma tran (N, so_class), "
            f"nhung nhan duoc {probabilities.shape}"
        )

    if probabilities.shape[0] != len(y_true):
        raise ValueError("So du doan khong khop so mau test.")

    if probabilities.shape[1] != len(class_names):
        raise ValueError(
            f"Model output {probabilities.shape[1]} class, "
            f"nhung dataset co {len(class_names)} class."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Output model co NaN hoac Inf.")

    # Assumes model output is a softmax probability distribution.
    row_sums = probabilities.sum(axis=1)

    if (
        np.any(probabilities < -1e-5)
        or np.any(probabilities > 1.00001)
        or not np.allclose(row_sums, 1.0, atol=1e-3)
    ):
        raise ValueError(
            "Output model co ve khong phai xac suat softmax. "
            "Can kiem tra activation cuoi trong model.py."
        )

    y_pred = np.argmax(probabilities, axis=1).astype(np.int64)
    confidence = np.max(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    # Calculate sparse categorical cross-entropy directly.
    # This avoids the one-hot/sparse label mismatch in model.evaluate().
    selected_probabilities = probabilities[
        np.arange(len(y_true)), y_true
    ]
    loss = float(
        np.mean(
            -np.log(
                np.clip(selected_probabilities, EPSILON, 1.0)
            )
        )
    )

    print(f"\nTest loss:     {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4%}")
    print(f"So mau dung:   {int(np.sum(y_pred == y_true))}/{len(y_true)}")

    return probabilities, y_pred, confidence, loss, accuracy


# ============================================================
# 7. SAVE CLASSIFICATION RESULTS
# ============================================================

def save_reports(
    y_true,
    y_pred,
    confidence,
    class_names,
    indices,
    wav_paths,
    probabilities,
):
    print_section("BAO CAO PHAN LOAI")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(report)

    report_path = OUTPUT_DIR / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("TINYML VOICE COMMAND - CLASSIFICATION REPORT\n\n")
        f.write(report)
        f.write("\n\n")
        f.write(f"Test samples: {len(y_true)}\n")
        f.write(
            f"Accuracy: {accuracy_score(y_true, y_pred):.6f}\n"
        )

    # Save predictions and probabilities for every class.
    csv_path = OUTPUT_DIR / "test_predictions.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.writer(f)

        header = [
            "test_position",
            "dataset_index",
            "wav_path",
            "true_label",
            "predicted_label",
            "confidence",
            "correct",
        ]

        header.extend(
            [f"prob_{name}" for name in class_names]
        )
        writer.writerow(header)

        for i in range(len(y_true)):
            true_name = class_names[int(y_true[i])]
            pred_name = class_names[int(y_pred[i])]

            row = [
                i,
                int(indices[i]),
                wav_paths[i],
                true_name,
                pred_name,
                f"{confidence[i]:.6f}",
                bool(y_true[i] == y_pred[i]),
            ]

            row.extend(
                f"{p:.6f}" for p in probabilities[i]
            )
            writer.writerow(row)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title("Confusion Matrix - Test Set")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Misclassified samples
    wrong_indices = np.where(y_true != y_pred)[0]

    print(f"\nSo mau du doan sai: {len(wrong_indices)}")

    for i in wrong_indices:
        print(
            f"Test #{i:02d} | "
            f"Dataset index={int(indices[i])} | "
            f"True={class_names[int(y_true[i])]} | "
            f"Pred={class_names[int(y_pred[i])]} | "
            f"Confidence={confidence[i]:.4f}"
        )
        print(f"  WAV: {wav_paths[i] or 'KHONG TIM THAY FILE WAV'}")

    print(f"\nDa luu classification report: {report_path}")
    print(f"Da luu predictions CSV:       {csv_path}")
    print(
        "Da luu confusion matrix:      "
        f"{OUTPUT_DIR / 'confusion_matrix.png'}"
    )


# ============================================================
# 8. PLOT TRAINING HISTORY
# ============================================================

def find_column(df, candidates):
    lookup = {str(c).lower(): c for c in df.columns}

    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def plot_training_history():
    print_section("BIỂU DO QUA TRINH TRAIN")

    if not HISTORY_PATH.exists():
        print(
            "Khong tim thay training_history.csv. "
            "Bo qua bieu do training history."
        )
        return

    try:
        df = pd.read_csv(HISTORY_PATH)
    except Exception as exc:
        print(f"Khong doc duoc training history: {exc}")
        return

    if df.empty:
        print("Training history rong.")
        return

    print("Training history columns:", list(df.columns))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    epoch_col = find_column(df, ["epoch"])
    epochs = (
        df[epoch_col].to_numpy()
        if epoch_col is not None
        else np.arange(1, len(df) + 1)
    )

    train_acc_col = find_column(
        df, ["accuracy", "acc", "sparse_categorical_accuracy"]
    )
    val_acc_col = find_column(
        df,
        [
            "val_accuracy",
            "val_acc",
            "val_sparse_categorical_accuracy",
        ],
    )

    if train_acc_col is not None:
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            epochs,
            df[train_acc_col],
            label="Train accuracy",
        )

        if val_acc_col is not None:
            ax.plot(
                epochs,
                df[val_acc_col],
                label="Validation accuracy",
            )

        ax.set_title("Training and Validation Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / "accuracy_curve.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

    train_loss_col = find_column(df, ["loss"])
    val_loss_col = find_column(df, ["val_loss"])

    if train_loss_col is not None:
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            epochs,
            df[train_loss_col],
            label="Train loss",
        )

        if val_loss_col is not None:
            ax.plot(
                epochs,
                df[val_loss_col],
                label="Validation loss",
            )

        ax.set_title("Training and Validation Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / "loss_curve.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

    print(f"Thu muc bieu do: {OUTPUT_DIR}")


# ============================================================
# 9. MAIN
# ============================================================

def main():
    print_section("DANH GIA MO HINH TINYML - VOICE COMMAND")
    print(f"Project root: {PROJECT_ROOT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_test,
        y_test,
        class_names,
        raw_wav_paths,
        indices,
    ) = load_test_data()

    wav_paths = resolve_wav_paths(raw_wav_paths)

    mean, std = load_normalization()
    X_test_normalized = normalize_features(
        X_test,
        mean,
        std,
    )

    model = load_model()

    (
        probabilities,
        y_pred,
        confidence,
        loss,
        accuracy,
    ) = predict_model(
        model,
        X_test_normalized,
        y_test,
        class_names,
    )

    save_reports(
        y_true=y_test,
        y_pred=y_pred,
        confidence=confidence,
        class_names=class_names,
        indices=indices,
        wav_paths=wav_paths,
        probabilities=probabilities,
    )

    plot_training_history()

    print_section("KET QUA CUOI CUNG")
    print(f"Test loss:     {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4%}")
    print(f"Best model:    {MODEL_PATH}")
    print(f"Normalization:{NORMALIZATION_PATH}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("\nDanh gia hoan tat.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nLOI: {exc}")
        raise