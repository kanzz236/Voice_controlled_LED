r"""Đánh giá KHÔNG RÒ RỈ: chia theo NHÓM (người nói / phiên thu), k-fold, dùng model và cách train của v0.

Vì sao cần: chia ngẫu nhiên theo clip (như split_dataset.py) cho cùng một người/phiên thu
vừa vào train vừa vào test, nên accuracy thường cao hơn thực tế. Ở đây mỗi nhóm chỉ nằm
đúng một phía (train, val hoặc test).

Nhóm được suy ra từ TÊN FILE:
  BAT_DEN.72rc4d67 (1).wav     -> nhóm "72rc4d67"  (mã phiên thu; dùng chung cho mọi lớp)
  Quang (3).wav, Dat.wav       -> nhóm "quang", "dat" (tên người)
  BAT_DEN_spk03_d30_0001.wav   -> nhóm "spk03"     (tên mới có người nói)

Cách chạy (từ thư mục training_v0):
    python tools\group_eval.py --dry-run                    # chỉ xem cách chia, không cần TensorFlow
    python tools\group_eval.py --note "v0, chia theo nhom"  # huấn luyện + đánh giá + ghi lịch sử

Tùy chọn để so sánh (mọi lần chạy đều được ghi vào lịch sử):
    --profile v0   model.py v0 + cách train của train.py v0 (mặc định)
    --profile v01   model DS-CNN cải tiến (tools\model_v01.py: BatchNorm momentum 0.9, ReLU6, stride)
                   + tăng cường dữ liệu (dịch thời gian, che frame, nhiễu) + class_weight
                   + early stopping theo val_accuracy (patience 40)
    --cmn          trừ trung bình theo thời gian của từng hệ số MFCC trong MỖI clip (bớt phụ thuộc mic/người)
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import history_utils as H

ROOT = H.ROOT
CLASS_NAMES = ["BAT_DEN", "TAT_DEN", "unknown", "Noise"]   # đúng thứ tự trong preprocessing.py v0

_NEW = re.compile(r"^(?:BAT_DEN|TAT_DEN|unknown|Noise)_((?:spk|ai)\d+)_d\d+", re.I)
_HASH = re.compile(r"^[A-Za-z_]+\.([0-9a-z]{6,10})\s*(?:\(\d+\))?\.wav$", re.I)
_NAME = re.compile(r"^([A-Za-z]+)\s*(?:\(\d+\))?\.wav$", re.I)


def original_name(filename):
    return re.sub(r"_aug_\d+(?=\.wav$)", "", Path(filename).name, flags=re.I)


def is_augmented(filename):
    return original_name(filename) != Path(filename).name


def original_key(filename):
    # Augment files are stored under the class directory, in aug_wave.
    path = Path(filename)
    return (path.parts[0].lower(), original_name(filename).lower())


def expand_training_folds(paths, y, splitter):
    originals = np.asarray([i for i, p in enumerate(paths) if not is_augmented(p)], dtype=int)
    by_key = {}
    for i in originals:
        key = original_key(paths[i])
        if key in by_key:
            raise ValueError(f"Duplicate original basename: {key}")
        by_key[key] = i
    children = {}
    for i, p in enumerate(paths):
        if is_augmented(p):
            parent = by_key.get(original_key(p))
            if parent is None or y[parent] != y[i]:
                raise ValueError(f"Missing or mismatched original: {p}")
            children.setdefault(parent, []).append(i)
    folds = []
    for tr, va, te in splitter(originals):
        tr, va, te = originals[tr], originals[va], originals[te]
        extra = [j for i in tr for j in children.get(i, [])]
        folds.append((np.concatenate([tr, np.asarray(extra, dtype=int)]), va, te))
    return folds


def group_of(filename):
    name = original_name(filename)
    for rx in (_NEW, _HASH, _NAME):
        m = rx.match(name)
        if m:
            return m.group(1).lower()
    return Path(name).stem.lower()   # tên lạ: coi mỗi file là một nhóm riêng (an toàn)


def load_from_folder(data_dir):
    """Chỉ đọc tên file (không cần librosa/TensorFlow): dùng cho --dry-run."""
    data_dir = Path(data_dir)
    paths, y = [], []
    for ci, cls in enumerate(CLASS_NAMES):
        for p in sorted((data_dir / cls).rglob("*.wav"), key=lambda q: q):
            paths.append(p.relative_to(data_dir).as_posix())
            y.append(ci)
    return paths, np.asarray(y, dtype=np.int64)


def make_folds(y, groups, n_splits=5, seed=2026, val_splits=6):
    """Trả về danh sách (train_idx, val_idx, test_idx); không nhóm nào nằm ở hai tập."""
    from sklearn.model_selection import StratifiedGroupKFold
    y, groups = np.asarray(y), np.asarray(groups)
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_classes = len(np.unique(y))
    folds = []
    for tr, te in outer.split(np.zeros(len(y)), y, groups):
        # Thử vài lần chia val khác nhau để tập val có đủ mọi lớp (lớp ít nhóm như Noise dễ bị thiếu).
        for attempt in range(30):
            inner = StratifiedGroupKFold(n_splits=val_splits, shuffle=True, random_state=seed + attempt)
            sub_tr, sub_va = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
            if len(np.unique(y[tr][sub_va])) == n_classes:
                break
        folds.append((tr[sub_tr], tr[sub_va], te))
    for tr, va, te in folds:
        gs = [set(groups[i]) for i in (tr, va, te)]
        assert not (gs[0] & gs[1]) and not (gs[0] & gs[2]) and not (gs[1] & gs[2]), "nhom bi trung"
    return folds


def describe_folds(folds, y, groups, class_names):
    lines = []
    for k, (tr, va, te) in enumerate(folds, 1):
        def cc(idx):
            c = Counter(y[idx].tolist())
            return " ".join(f"{class_names[i][:3]}={c.get(i, 0)}" for i in range(len(class_names)))
        lines.append(f"Fold {k}: train {len(tr)} ({cc(tr)}) | val {len(va)} ({cc(va)}) | test {len(te)} ({cc(te)})")
        lines.append(f"        nhom test: {', '.join(sorted(set(groups[te])))}")
        for name, idx in (("train", tr), ("val", va), ("test", te)):
            missing = [class_names[i] for i in range(len(class_names)) if not np.any(y[idx] == i)]
            if missing:
                lines.append(f"        CANH BAO: tap {name} thieu lop {', '.join(missing)}")
    return lines


def apply_cmn(X):
    """Trừ trung bình theo thời gian của từng hệ số MFCC trong mỗi clip (X: N x frame x hệ số)."""
    return (X - X.mean(axis=1, keepdims=True)).astype(np.float32)

def fit_model(X, y, tr, va, class_names, seed, epochs, batch_size=16, profile="v01"):
    """Huấn luyện model cho một lần chia (tr, va) và trả về (model, prep, hist, mean, std)."""
    import random
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.keras.backend.clear_session()

    mean = X[tr].mean(axis=(0, 1), keepdims=True)
    std = np.maximum(X[tr].std(axis=(0, 1), keepdims=True), 1e-6)

    def prep(a):
        return ((a - mean) / std)[..., np.newaxis].astype("float32")

    K = len(class_names)
    shape = (X.shape[1], X.shape[2], 1)

    if profile == "v01":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from model_v01 import build_model as build_v01

        model = build_v01(input_shape=shape, num_classes=K)
        counts = np.bincount(y[tr], minlength=K)
        class_weight = {i: float(len(tr) / (K * max(int(c), 1))) for i, c in enumerate(counts)}
        frames = X.shape[1]

        def augment(x, label):
            shift = tf.random.uniform([], -4, 5, dtype=tf.int32)
            x = tf.pad(x, [[4, 4], [0, 0], [0, 0]])
            x = tf.slice(x, [4 + shift, 0, 0], [frames, X.shape[2], 1])
            width = tf.random.uniform([], 0, 7, dtype=tf.int32)
            start = tf.random.uniform([], 0, frames - 6, dtype=tf.int32)
            idx = tf.range(frames)
            keep = tf.logical_or(idx < start, idx >= start + width)
            x = x * tf.cast(keep, tf.float32)[:, None, None]
            return x + tf.random.normal(tf.shape(x), stddev=0.1), label

        ds = (
            tf.data.Dataset.from_tensor_slices((prep(X[tr]), y[tr]))
            .shuffle(len(tr), seed=seed, reshuffle_each_iteration=True)
            .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=40,
                min_delta=1e-4,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5
            ),
        ]
        hist = model.fit(
            ds,
            validation_data=(prep(X[va]), y[va]),
            epochs=epochs,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=0,
        )
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from model import build_model

        model = build_model(input_shape=shape, num_classes=K)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=20, min_delta=1e-4, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5
            ),
        ]
        hist = model.fit(
            prep(X[tr]),
            y[tr],
            validation_data=(prep(X[va]), y[va]),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            callbacks=callbacks,
            verbose=0,
        )

    return model, prep, hist, mean, std



def train_and_eval(X, y, tr, va, te, class_names, seed, epochs, batch_size=16, profile="v0"):
    """Huấn luyện rồi dự đoán tập test. profile v0 = đúng công thức train.py v0; v01 = bản cải tiến."""
    import random
    import tensorflow as tf
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
    tf.keras.backend.clear_session()
    mean = X[tr].mean(axis=(0, 1), keepdims=True)
    std = np.maximum(X[tr].std(axis=(0, 1), keepdims=True), 1e-6)

    def prep(a):
        return ((a - mean) / std)[..., np.newaxis].astype("float32")

    K = len(class_names)
    shape = (X.shape[1], X.shape[2], 1)
    if profile == "v01":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from model_v01 import build_model as build_v01

        model = build_v01(input_shape=shape, num_classes=K)
        counts = np.bincount(y[tr], minlength=K)
        class_weight = {i: float(len(tr) / (K * max(int(c), 1))) for i, c in enumerate(counts)}
        frames = X.shape[1]

        def augment(x, label):   # giống train.py bản cải tiến: dịch thời gian, che frame, nhiễu
            shift = tf.random.uniform([], -4, 5, dtype=tf.int32)
            x = tf.pad(x, [[4, 4], [0, 0], [0, 0]])
            x = tf.slice(x, [4 + shift, 0, 0], [frames, X.shape[2], 1])
            width = tf.random.uniform([], 0, 7, dtype=tf.int32)
            start = tf.random.uniform([], 0, frames - 6, dtype=tf.int32)
            idx = tf.range(frames)
            keep = tf.logical_or(idx < start, idx >= start + width)
            x = x * tf.cast(keep, tf.float32)[:, None, None]
            return x + tf.random.normal(tf.shape(x), stddev=0.1), label

        ds = (tf.data.Dataset.from_tensor_slices((prep(X[tr]), y[tr]))
              .shuffle(len(tr), seed=seed, reshuffle_each_iteration=True)
              .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size).prefetch(tf.data.AUTOTUNE))
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=40,
                                             min_delta=1e-4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5),
        ]
        hist = model.fit(ds, validation_data=(prep(X[va]), y[va]), epochs=epochs,
                         class_weight=class_weight, callbacks=callbacks, verbose=0)
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from model import build_model   # model.py v0 của bạn

        model = build_model(input_shape=shape, num_classes=K)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, min_delta=1e-4,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5),
        ]
        hist = model.fit(prep(X[tr]), y[tr], validation_data=(prep(X[va]), y[va]),
                         epochs=epochs, batch_size=batch_size, shuffle=True,
                         callbacks=callbacks, verbose=0)
    prob = model.predict(prep(X[te]), verbose=0)
    return {"prob": prob, "pred": prob.argmax(axis=1),
            "epochs_run": len(hist.history["loss"]),
            "best_val_loss": float(min(hist.history["val_loss"]))}


def run_cv(X, y, groups, class_names, folds, trainer, seed, epochs):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    labels = list(range(len(class_names)))
    results, all_true, all_pred = [], [], []
    for k, (tr, va, te) in enumerate(folds, 1):
        out = trainer(X, y, tr, va, te, class_names, seed, epochs)
        pred, yt = np.asarray(out["pred"]), y[te]
        loss = float(np.mean(-np.log(np.clip(out["prob"][np.arange(len(te)), yt], 1e-8, 1.0))))
        acc = float(accuracy_score(yt, pred))
        f1 = float(f1_score(yt, pred, labels=labels, average="macro", zero_division=0))
        per_group = {}
        for g in sorted({str(x) for x in groups[te]}):
            m = np.asarray([str(x) == g for x in groups[te]])
            per_group[g] = [int(np.sum(pred[m] == yt[m])), int(m.sum())]
        results.append({"fold": k, "n_test": int(len(te)), "accuracy": acc, "macro_f1": f1,
                        "per_group": per_group,
                        "test_loss": loss, "epochs_run": out["epochs_run"],
                        "best_val_loss": out["best_val_loss"],
                        "test_groups": sorted({str(g) for g in groups[te]})})
        all_true.append(yt); all_pred.append(pred)
        print(f"Fold {k}: accuracy={acc:.4f}  macro_f1={f1:.4f}  loss={loss:.4f}  "
              f"epochs={out['epochs_run']}  test={len(te)} clip  nhom={results[-1]['test_groups']}")
    yt, yp = np.concatenate(all_true), np.concatenate(all_pred)
    cm = confusion_matrix(yt, yp, labels=labels)
    return results, cm, float(accuracy_score(yt, yp))


def build_report(results, cm, pooled, folds, y, groups, class_names):
    accs = np.array([r["accuracy"] for r in results])
    f1s = np.array([r["macro_f1"] for r in results])
    lines = ["KET QUA DANH GIA THEO NHOM (khong ro ri)", ""]
    lines += describe_folds(folds, y, groups, class_names) + [""]
    lines += [f"Fold {r['fold']}: accuracy={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f} "
              f"(test {r['n_test']} clip, nhom {r['test_groups']})" for r in results]
    lines += ["", f"Accuracy trung binh {len(results)} fold: {accs.mean():.4f} +- {accs.std():.4f} "
                  f"(thap nhat {accs.min():.4f}, cao nhat {accs.max():.4f})",
              f"Accuracy gop tat ca fold: {pooled:.4f} | macro F1 trung binh: {f1s.mean():.4f}", "",
              "Confusion matrix cong don (hang = that, cot = du doan):",
              " " * 10 + "".join(f"{n[:8]:>10s}" for n in class_names)]
    for i, n in enumerate(class_names):
        lines.append(f"{n[:9]:9s} " + "".join(f"{cm[i, j]:10d}" for j in range(len(class_names))))
    lines += ["", "Do chinh xac theo tung nhom (moi nhom nam o dung mot fold test), thap -> cao:"]
    per_group = {}
    for r in results:
        for key, (correct, total) in r.get("per_group", {}).items():
            old = per_group.get(key, (0, 0))
            per_group[key] = (old[0] + correct, old[1] + total)
    for g, (c, n) in sorted(per_group.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1)):
        lines.append(f"  {g:12s} {c:3d}/{n:<3d} = {c / max(n, 1):6.1%}")
    lines += ["", "Recall / precision tung lop:"]
    for i, n in enumerate(class_names):
        tp = cm[i, i]
        lines.append(f"  {n:8s} recall={tp / max(cm[i].sum(), 1):.3f}  precision={tp / max(cm[:, i].sum(), 1):.3f}"
                     f"  (n={int(cm[i].sum())})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "dataset_1s"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--npz", default=str(ROOT / "training" / "processed" / "mfcc_dataset.npz"),
                    help="file MFCC do preprocessing.py tạo (phải khớp với --data_dir)")
    ap.add_argument("--profile", choices=["v0", "v01"], default="v0")
    ap.add_argument("--cmn", action="store_true", help="trừ trung bình MFCC theo từng clip")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in cách chia, không huấn luyện")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    npz_path = Path(args.npz)
    if args.dry_run:
        paths, y = load_from_folder(args.data_dir)
        X = None
    else:
        if not npz_path.is_file():
            sys.exit(f"LOI: chua co {npz_path}. Hay chay preprocessing.py truoc.")
        with np.load(npz_path, allow_pickle=False) as d:
            X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
            paths = [str(p) for p in d["file_paths"]]
            names_in_file = [str(c) for c in d["class_names"]]
        if names_in_file != CLASS_NAMES:
            print(f"Luu y: thu tu lop trong du lieu la {names_in_file}")
    class_names = CLASS_NAMES
    groups = np.asarray([group_of(p) for p in paths])

    print(f"Tong {len(y)} clip, {len(set(groups))} nhom. Nhom theo lop:")
    for i, cls in enumerate(class_names):
        print(f"  {cls:8s} {int(np.sum(y == i)):4d} clip, {len(set(groups[y == i])):2d} nhom")
    folds = expand_training_folds(paths, y, lambda orig: make_folds(y[orig], groups[orig], args.folds, args.seed))
    print("\nCach chia (khong nhom nao nam o hai tap):")
    print("\n".join(describe_folds(folds, y, groups, class_names)))
    if args.dry_run:
        return

    if args.cmn:
        X = apply_cmn(X)
    print(f"\nBat dau huan luyen: profile={args.profile}, cmn={'co' if args.cmn else 'khong'} "
          f"(moi fold mot model, co the mat vai phut)...\n")

    def trainer(*a):
        return train_and_eval(*a, profile=args.profile)

    results, cm, pooled = run_cv(X, y, groups, class_names, folds, trainer, args.seed, args.epochs)
    report = build_report(results, cm, pooled, folds, y, groups, class_names)
    print("\n" + report)

    accs = np.array([r["accuracy"] for r in results])
    f1s = np.array([r["macro_f1"] for r in results])
    losses = np.array([r["test_loss"] for r in results])
    run_id = H.new_run_id()
    fp = H.dataset_fingerprint(args.data_dir) if Path(args.data_dir).is_dir() else {}
    row = {
        "run_id": run_id, "timestamp": run_id, "kind": "group_cv", "note": args.note,
        "model_version": args.profile, "split": f"group_{args.folds}fold",
        "features": "cmn" if args.cmn else "raw",
        "accuracy": float(accs.mean()), "accuracy_std": float(accs.std()), "accuracy_pooled": pooled,
        "macro_f1": float(f1s.mean()), "test_loss": float(losses.mean()), "n_folds": len(results),
        "n_test": int(sum(r["n_test"] for r in results)),
        "epochs_run": float(np.mean([r["epochs_run"] for r in results])),
        "seed": args.seed, "epochs_max": args.epochs, "batch_size": 16, "learning_rate": 1e-3,
        "class_counts": fp.get("per_class"), "dataset_fingerprint": fp.get("hash"),
        "script_hashes": H.script_hashes(), "env": H.env_versions(),
    }
    run_dir, _ = H.snapshot(run_id, [], dict(row, folds=results, confusion_matrix=cm.tolist()))
    (run_dir / "group_cv_report.txt").write_text(report, encoding="utf-8")
    row["artifacts"] = f"history/runs/{run_id}"
    target = H.append_history(row)
    print(f"\nDa ghi lich su: {target}\nBao cao: {run_dir / 'group_cv_report.txt'}")


if __name__ == "__main__":
    main()
