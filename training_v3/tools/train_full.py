r"""Huấn luyện KHÔNG chia theo người/nhóm ("train full"): chia ngẫu nhiên theo clip.

Có hai việc, chọn bằng tham số:
  (mặc định) k-fold NGẪU NHIÊN theo clip -> accuracy để THAM KHẢO / so với các con số cũ.
             Cùng một người/phiên thu vừa ở train vừa ở test nên số này LẠC QUAN (không phản ánh người lạ).
  --final    huấn luyện model cuối cùng trên TOÀN BỘ dữ liệu (chỉ giữ ~10% ngẫu nhiên làm val để dừng sớm)
             và lưu vào training\models_full\<cấu hình>\. Model này không có tập test độc lập,
             nên không có accuracy đáng tin; tập val chung người với train.

Cách chạy (từ thư mục training_v0, sau khi đã chạy preprocessing.py):
    python tools\train_full.py --profile v01 --cmn --note "train full, chia ngau nhien"
    python tools\train_full.py --profile v01 --cmn --folds 0 --final --note "model cuoi tren toan bo du lieu"
Mọi lần chạy đều được ghi vào history\training_history.csv.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import history_utils as H
import group_eval as G

ROOT = H.ROOT


def random_folds(y, n_splits, seed, val_ratio=0.15):
    """k-fold ngẫu nhiên theo clip, cân bằng theo lớp; val lấy từ phần train."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    folds = []
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in outer.split(np.zeros(len(y)), y):
        sub_tr, sub_va = train_test_split(np.arange(len(tr)), test_size=val_ratio,
                                          random_state=seed, stratify=y[tr])
        folds.append((tr[sub_tr], tr[sub_va], te))
    return folds


def save_final(model, mean, std, class_names, args, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "final_model.keras")
    np.savez(out_dir / "normalization.npz", mean=mean.astype(np.float32), std=std.astype(np.float32),
             class_names=np.asarray(class_names), cmn=np.asarray(bool(args.cmn)),
             profile=np.asarray(args.profile))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "dataset_1s"))
    ap.add_argument("--npz", default=str(ROOT / "training" / "processed" / "mfcc_dataset.npz"))
    ap.add_argument("--profile", choices=["v0", "v01"], default="v01")
    ap.add_argument("--cmn", action="store_true")
    ap.add_argument("--folds", type=int, default=5, help="số fold ngẫu nhiên; 0 = bỏ qua bước đánh giá")
    ap.add_argument("--final", action="store_true", help="huấn luyện và lưu model cuối trên toàn bộ dữ liệu")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    npz_path = Path(args.npz)
    if not npz_path.is_file():
        sys.exit(f"LOI: chua co {npz_path}. Hay chay preprocessing.py truoc.")
    with np.load(npz_path, allow_pickle=False) as d:
        X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
        paths = [str(p) for p in d["file_paths"]]
    class_names = G.CLASS_NAMES
    groups = np.asarray([G.group_of(p) for p in paths])
    if args.cmn:
        X = G.apply_cmn(X)
    tag = f"{args.profile}{'+cmn' if args.cmn else ''}"
    fp = H.dataset_fingerprint(args.data_dir) if Path(args.data_dir).is_dir() else {}
    common = {"model_version": args.profile, "features": "cmn" if args.cmn else "raw",
              "seed": args.seed, "epochs_max": args.epochs, "batch_size": 16, "learning_rate": 1e-3,
              "class_counts": fp.get("per_class"), "dataset_fingerprint": fp.get("hash"),
              "script_hashes": H.script_hashes(), "env": H.env_versions()}
    print(f"{len(y)} clip, cau hinh {tag}. CHIA NGAU NHIEN THEO CLIP (khong tach nguoi/nhom).\n")

    # ---------- 1) đánh giá k-fold ngẫu nhiên ----------
    if args.folds > 0:
        folds = G.expand_training_folds(paths, y, lambda orig: random_folds(y[orig], args.folds, args.seed))
        print(f"Bat dau {args.folds}-fold ngau nhien ({tag})...\n")

        def trainer(*a):
            return G.train_and_eval(*a, profile=args.profile)

        results, cm, pooled = G.run_cv(X, y, groups, class_names, folds, trainer, args.seed, args.epochs)
        report = G.build_report(
           results, cm, pooled, folds, y, groups, class_names
)

        print("\n" + report)
        accs = np.array([r["accuracy"] for r in results])
        f1s = np.array([r["macro_f1"] for r in results])
        run_id = H.new_run_id()
        row = dict(common, run_id=run_id, timestamp=run_id, kind="random_cv", note=args.note,
                   split=f"random_clip_{args.folds}fold", accuracy=float(accs.mean()),
                   accuracy_std=float(accs.std()), accuracy_pooled=pooled, macro_f1=float(f1s.mean()),
                   test_loss=float(np.mean([r["test_loss"] for r in results])), n_folds=len(results),
                   n_test=int(sum(r["n_test"] for r in results)),
                   epochs_run=float(np.mean([r["epochs_run"] for r in results])))
        run_dir, _ = H.snapshot(run_id, [], dict(row, folds=results, confusion_matrix=cm.tolist()))
        (run_dir / "random_cv_report.txt").write_text(report, encoding="utf-8")
        row["artifacts"] = f"history/runs/{run_id}"
        print(f"\nDa ghi lich su: {H.append_history(row)}\nBao cao: {run_dir / 'random_cv_report.txt'}")

    # ---------- 2) model cuối trên toàn bộ dữ liệu ----------
    if args.final:
        from sklearn.model_selection import train_test_split
        def final_split(orig):
            tr, va = train_test_split(np.arange(len(orig)), test_size=0.10, random_state=args.seed, stratify=y[orig])
            return [(tr, va, np.asarray([], dtype=int))]
        tr, va, _ = G.expand_training_folds(paths, y, final_split)[0]
        print(f"\nHuan luyen model cuoi tren toan bo du lieu ({tag}): train {len(tr)}, val {len(va)} (ngau nhien, de dung som)...")
        model, prep, hist, mean, std = G.fit_model(X, y, tr, va, class_names, args.seed, args.epochs,
                                                   profile=args.profile)
        val_acc = float(np.mean(model.predict(prep(X[va]), verbose=0).argmax(axis=1) == y[va]))
        out_dir = ROOT / "training" / "models_full" / tag.replace("+", "_")
        save_final(model, mean, std, class_names, args, out_dir)
        run_id = H.new_run_id()
        row = dict(common, run_id=run_id, timestamp=run_id, kind="final_all_data", note=args.note,
                   split="all_data_val10", n_train=len(tr), n_val=len(va),
                   epochs_run=len(hist.history["loss"]),
                   best_val_loss=float(min(hist.history["val_loss"])), best_val_acc=val_acc)
        run_dir, _ = H.snapshot(run_id, [out_dir / "final_model.keras", out_dir / "normalization.npz"],
                                dict(row, ghi_chu="val chung nguoi voi train: KHONG phai accuracy cho nguoi la"))
        row["artifacts"] = f"history/runs/{run_id}"
        H.append_history(row)
        print(f"\nDa luu model: {out_dir}")
        print(f"Val accuracy = {val_acc:.2%}  (val chung nguoi voi train, KHONG dung de bao cao accuracy cho nguoi la)")
        print(f"Da ghi lich su (cot accuracy de trong vi khong co tap test doc lap): {H.HISTORY_CSV}")


if __name__ == "__main__":
    main()
