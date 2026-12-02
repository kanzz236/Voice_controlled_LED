r"""Kiểm tra môi trường và dữ liệu trước khi chạy. Chạy từ thư mục training_v0:
    python tools\check_env.py
"""
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ["numpy", "scikit-learn", "pandas", "matplotlib", "librosa", "soundfile", "tensorflow"]
ok = True

print(f"Python {sys.version.split()[0]}  ({sys.executable})")
print(f"Thu muc goc: {ROOT}")
if Path.cwd().resolve() != ROOT:
    print(f"CANH BAO: ban dang dung o {Path.cwd()}, hay cd vao {ROOT} truoc khi chay cac lenh con lai.")
    ok = False

print("\nThu vien:")
for pkg in REQUIRED:
    try:
        print(f"  {pkg:14s} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"  {pkg:14s} THIEU  ->  python -m pip install {pkg}")
        ok = False

print("\nFile code trong src/:")
for name in ("model.py", "preprocessing.py", "split_dataset.py", "train.py", "evaluate.py"):
    here = (ROOT / "src" / name).is_file()
    print(f"  {name:18s} {'co' if here else 'THIEU'}")
    ok &= here

print("\nDu lieu dataset_1s:")
data = ROOT / "dataset_1s"
for cls in ["BAT_DEN", "TAT_DEN", "unknown", "Noise"]:
    n = len(list((data / cls).rglob("*.wav"))) if (data / cls).is_dir() else None
    print(f"  {cls:8s} {'THIEU THU MUC' if n is None else str(n) + ' file wav'}")
    ok &= bool(n)

if not ok:
    print("\n=> Con van de o tren, hay sua truoc khi chay.")
    sys.exit(1)
print("\n=> OK, co the chay.")
