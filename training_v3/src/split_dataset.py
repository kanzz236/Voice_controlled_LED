
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_SEED = 2026

DATA_FILE = Path("training/processed/mfcc_dataset.npz")
OUTPUT_DIR = Path("training/processed/splits")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Khong tim thay du lieu: {DATA_FILE}"
        )

    if not np.isclose(TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 1.0):
        raise ValueError("Tong ty le chia phai bang 1.")

    data = np.load(DATA_FILE, allow_pickle=False)

    X = data["X"]
    y = data["y"]
    class_names = data["class_names"]

    if len(X) != len(y):
        raise ValueError("So mau X va y khong khop.")

    if len(np.unique(y)) != len(class_names):
        raise ValueError("So nhan khong khop voi class_names.")

    indices = np.arange(len(y))

    # Chia 70% train, 30% tam thoi de chia tiep.
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=VAL_RATIO + TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    # Chia phan 30% con lai thanh validation va test.
    temp_y = y[temp_idx]
    relative_test_ratio = TEST_RATIO / (VAL_RATIO + TEST_RATIO)

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=RANDOM_SEED,
        stratify=temp_y,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }

    for split_name, split_idx in splits.items():
        output_file = OUTPUT_DIR / f"{split_name}.npz"

        np.savez_compressed(
            output_file,
            X=X[split_idx].astype(np.float32),
            y=y[split_idx].astype(np.int64),
            class_names=class_names,
            indices=split_idx.astype(np.int64),
        )

        print(f"\n{split_name.upper()}: {len(split_idx)} mau")
        print(f"File: {output_file}")

        for label_id, class_name in enumerate(class_names):
            count = int(np.sum(y[split_idx] == label_id))
            print(f"  {class_name:10s}: {count}")

    # Dam bao khong co chi so trung lap giua cac tap.
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    assert len(train_idx) + len(val_idx) + len(test_idx) == len(y)

    print("\nDa chia tap thanh cong.")
    print("Random seed:", RANDOM_SEED)
    print("Tong so mau:", len(y))


if __name__ == "__main__":
    main()
