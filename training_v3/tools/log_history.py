r"""Ghi lịch sử một lần chạy pipeline v0 (preprocessing -> split -> train -> evaluate).

Chạy SAU khi đã chạy evaluate.py, từ thư mục training_v0:
    python tools\log_history.py --note "v0 goc, chia ngau nhien theo clip"

Đọc: training/logs/training_history.csv (log từng epoch của train.py) và
     training/evaluation/test_predictions.csv (kết quả của evaluate.py).
Ghi: history/training_history.csv (thêm 1 dòng) + history/runs/<run_id>/ (bản sao kết quả).
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import history_utils as H

ROOT = H.ROOT
TRAIN_DIR = ROOT / "training"


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def hyperparams_from_train_py():
    """Đọc SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE từ src/train.py."""
    out = {}
    path = ROOT / "src" / "train.py"
    if not path.is_file():
        return out
    text = path.read_text(encoding="utf-8")
    for key, name, cast in (("seed", "SEED", int), ("epochs_max", "EPOCHS", int),
                            ("batch_size", "BATCH_SIZE", int), ("learning_rate", "LEARNING_RATE", float)):
        m = re.search(rf"^{name}\s*=\s*([0-9.eE+-]+)", text, flags=re.M)
        if m:
            out[key] = int(float(m.group(1))) if cast is int else float(m.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="", help="ghi chú cho lần chạy này")
    ap.add_argument("--kind", default="pipeline_v0")
    ap.add_argument("--model-version", default="v0")
    ap.add_argument("--split", default="random_clip", help="cách chia dữ liệu của lần chạy này")
    ap.add_argument("--data_dir", default=str(ROOT / "dataset_1s"))
    args = ap.parse_args()

    pred_path = TRAIN_DIR / "evaluation" / "test_predictions.csv"
    if not pred_path.is_file():
        sys.exit(f"LOI: chua co {pred_path}. Hay chay evaluate.py truoc.")

    # ---- kết quả trên tập test ----
    rows = read_csv_rows(pred_path)
    prob_cols = [c for c in rows[0].keys() if c.startswith("prob_")]
    class_names = [c[len("prob_"):] for c in prob_cols]
    y_true = [r["true_label"] for r in rows]
    y_pred = [r["predicted_label"] for r in rows]
    if not class_names:
        class_names = sorted(set(y_true) | set(y_pred))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0)
    test_loss = None
    if prob_cols:
        losses = [-math.log(max(float(r[f"prob_{r['true_label']}"]), 1e-8)) for r in rows]
        test_loss = float(np.mean(losses))
    per_class = classification_report(y_true, y_pred, labels=class_names,
                                      output_dict=True, zero_division=0)

    # ---- log từng epoch ----
    best_epoch = best_val_loss = best_val_acc = epochs_run = None
    log_path = TRAIN_DIR / "logs" / "training_history.csv"
    if log_path.is_file():
        epochs = read_csv_rows(log_path)
        epochs_run = len(epochs)
        if epochs and "val_loss" in epochs[0]:
            i = min(range(len(epochs)), key=lambda k: float(epochs[k]["val_loss"]))
            best_epoch = int(float(epochs[i].get("epoch", i))) + 1
            best_val_loss = float(epochs[i]["val_loss"])
            best_val_acc = float(epochs[i]["val_accuracy"]) if "val_accuracy" in epochs[i] else None

    # ---- kích thước các tập và số clip mỗi lớp ----
    sizes = {}
    for name in ("train", "val", "test"):
        p = TRAIN_DIR / "processed" / "splits" / f"{name}.npz"
        if p.is_file():
            with np.load(p, allow_pickle=False) as d:
                sizes[name] = int(len(d["y"]))
    fp = H.dataset_fingerprint(args.data_dir) if Path(args.data_dir).is_dir() else {}

    run_id = H.new_run_id()
    row = {
        "run_id": run_id, "timestamp": run_id, "kind": args.kind, "note": args.note,
        "model_version": args.model_version, "split": args.split,
        "accuracy": acc, "macro_f1": macro_f1, "test_loss": test_loss,
        "n_train": sizes.get("train"), "n_val": sizes.get("val"), "n_test": sizes.get("test", len(rows)),
        "epochs_run": epochs_run, "best_epoch": best_epoch,
        "best_val_loss": best_val_loss, "best_val_acc": best_val_acc,
        "class_counts": fp.get("per_class"), "dataset_fingerprint": fp.get("hash"),
        "script_hashes": H.script_hashes(), "env": H.env_versions(),
    }
    row.update(hyperparams_from_train_py())

    files = [
        TRAIN_DIR / "evaluation" / n for n in (
            "classification_report.txt", "test_predictions.csv", "confusion_matrix.png",
            "accuracy_curve.png", "loss_curve.png")
    ] + [
        (log_path, "training_log_epochs.csv"),
        TRAIN_DIR / "models" / "best_model.keras",
        TRAIN_DIR / "models" / "normalization.npz",
    ]
    info = dict(row, per_class=per_class)
    run_dir, saved = H.snapshot(run_id, files, info)
    row["artifacts"] = f"history/runs/{run_id}"
    target = H.append_history(row)

    print(f"Da ghi lich su: {target}")
    print(f"Ban sao ket qua: {run_dir}  ({len(saved)} file)")
    print(f"Test accuracy = {acc:.4%} | macro F1 = {macro_f1:.4f} | so mau test = {len(rows)}")
    print("Luu y: day la chia NGAU NHIEN theo clip nen co the lac quan; xem them tools\\group_eval.py.")


if __name__ == "__main__":
    main()
