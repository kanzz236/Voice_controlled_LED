"""Tiện ích ghi LỊCH SỬ HUẤN LUYỆN, dùng chung cho log_history.py và group_eval.py.

Mỗi lần chạy được ghi thành một dòng trong history/training_history.csv (mở bằng Excel được),
và các file kết quả được sao lưu vào history/runs/<run_id>/ để không bị ghi đè ở lần sau.
"""
import csv
import hashlib
import json
import platform
import shutil
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY_DIR = ROOT / "history"
HISTORY_CSV = HISTORY_DIR / "training_history.csv"
RUNS_DIR = HISTORY_DIR / "runs"

COLUMNS = [
    "run_id", "timestamp", "kind", "note", "model_version", "split",
    "accuracy", "accuracy_std", "accuracy_pooled", "macro_f1", "test_loss",
    "n_train", "n_val", "n_test", "n_folds",
    "epochs_run", "best_epoch", "best_val_loss", "best_val_acc",
    "seed", "epochs_max", "batch_size", "learning_rate",
    "class_counts", "dataset_fingerprint", "script_hashes", "env", "artifacts",
]


def new_run_id():
    """Mã lần chạy theo giờ (YYYYMMDD-HHMMSS); thêm hậu tố nếu trùng để không ghi đè bản sao cũ."""
    base = datetime.now().strftime("%Y%m%d-%H%M%S")
    rid, n = base, 1
    while (RUNS_DIR / rid).exists():
        n += 1
        rid = f"{base}-{n}"
    return rid


def sha256_of(path, n=12):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def script_hashes(src_dir=None):
    src = Path(src_dir) if src_dir else ROOT / "src"
    return {p.name: sha256_of(p) for p in sorted(src.glob("*.py"))}


def dataset_fingerprint(dataset_dir=None):
    d = Path(dataset_dir) if dataset_dir else ROOT / "dataset_1s"
    entries, per_class = [], {}
    for p in sorted(d.rglob("*.wav")):
        entries.append(f"{p.relative_to(d).as_posix()}:{p.stat().st_size}")
        per_class[p.parent.name] = per_class.get(p.parent.name, 0) + 1
    digest = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()[:12]
    return {"hash": digest, "n_files": len(entries), "per_class": per_class}


def env_versions():
    out = {"python": platform.python_version(), "os": platform.platform()}
    for pkg in ("tensorflow", "keras", "numpy", "scikit-learn", "librosa",
                "soundfile", "pandas", "matplotlib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6f}"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return "" if v is None else str(v)


def append_history(row):
    """Thêm một dòng vào history/training_history.csv (tự mở rộng cột nếu có cột mới)."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    row = {k: _fmt(v) for k, v in row.items()}
    fieldnames, existing = list(COLUMNS), []
    if HISTORY_CSV.is_file():
        with open(HISTORY_CSV, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            existing = list(reader)
            for name in reader.fieldnames or []:
                if name not in fieldnames:
                    fieldnames.append(name)
    for k in row:
        if k not in fieldnames:
            fieldnames.append(k)

    target = HISTORY_CSV
    try:
        f = open(target, "w", newline="", encoding="utf-8-sig")
    except PermissionError:   # thường do đang mở bằng Excel
        target = HISTORY_DIR / f"training_history_{new_run_id()}.csv"
        print(f"CANH BAO: khong ghi duoc {HISTORY_CSV.name} (dang mo bang Excel?). Ghi tam vao {target.name}")
        f = open(target, "w", newline="", encoding="utf-8-sig")
    with f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(existing)
        w.writerow(row)
    return target


def snapshot(run_id, files, info):
    """Sao lưu file kết quả vào history/runs/<run_id>/ và ghi run_info.json.

    files: danh sách đường dẫn, hoặc (đường dẫn, tên mới).
    """
    d = RUNS_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    saved = []
    for item in files:
        path, name = (item if isinstance(item, tuple) else (item, Path(item).name))
        path = Path(path)
        if path.is_file():
            shutil.copy2(path, d / name)
            saved.append(name)
    (d / "run_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return d, saved
