
from pathlib import Path
import argparse

import librosa
import numpy as np
import soundfile as sf


# ============================================================
# CAU HINH DU LIEU
# ============================================================

SAMPLE_RATE = 16000
CLIP_DURATION = 1.0
TARGET_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION)

N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 256

# Giu thu tu nhan co dinh de train va predict dung cung mapping.
CLASS_NAMES = [
    "BAT_DEN",
    "TAT_DEN",
    "unknown",
    "Noise",
]


# ============================================================
# DOC VA CHUAN HOA TIN HIEU
# ============================================================

def load_audio(file_path):
    """
    Doc WAV, chuyen ve mono va resample ve 16 kHz neu can.

    Returns:
        audio: waveform float32
        original_sr: tan so lay mau ban dau
        original_duration: thoi luong ban dau (giay)
    """
    audio, original_sr = sf.read(
        str(file_path),
        dtype="float32",
        always_2d=True,
    )

    if audio.size == 0 or audio.shape[0] == 0:
        raise ValueError("Tep am thanh rong.")

    # Neu co nhieu kenh, lay trung binh cac kenh de tao mono.
    audio = np.mean(audio, axis=1, dtype=np.float32)

    original_duration = len(audio) / original_sr

    # Dua ve tan so lay mau muc tieu.
    if original_sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=original_sr,
            target_sr=SAMPLE_RATE,
        )

    audio = np.asarray(audio, dtype=np.float32)

    if not np.all(np.isfinite(audio)):
        raise ValueError("Tin hieu chua NaN hoac Infinity.")

    return audio, original_sr, original_duration


def fix_audio_length(audio):
    """
    Dua waveform ve dung 16000 mau.

    - Dai hon 16000 mau: cat o giua.
    - Ngan hon 16000 mau: dem zero o ca hai dau.
    """
    current_length = len(audio)

    if current_length > TARGET_SAMPLES:
        start = (current_length - TARGET_SAMPLES) // 2
        audio = audio[start:start + TARGET_SAMPLES]

    elif current_length < TARGET_SAMPLES:
        missing = TARGET_SAMPLES - current_length
        pad_left = missing // 2
        pad_right = missing - pad_left

        audio = np.pad(
            audio,
            (pad_left, pad_right),
            mode="constant",
            constant_values=0.0,
        )

    return np.asarray(audio, dtype=np.float32)


# ============================================================
# TRICH XUAT MFCC
# ============================================================

def extract_mfcc(audio):
    """
    Input:
        audio: waveform mono, 16000 mau, float32

    Output:
        MFCC shape (n_frames, 13)
    """
    if len(audio) != TARGET_SAMPLES:
        raise ValueError(
            f"Waveform phai co {TARGET_SAMPLES} mau, "
            f"nhung nhan duoc {len(audio)} mau."
        )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        center=True,
        pad_mode="constant",
    )

    # Librosa tra ve (n_mfcc, n_frames).
    # Chuyen thanh (n_frames, n_mfcc).
    mfcc = mfcc.T

    mfcc = np.asarray(mfcc, dtype=np.float32)

    if not np.all(np.isfinite(mfcc)):
        raise ValueError("Ma tran MFCC chua NaN hoac Infinity.")

    return mfcc


# ============================================================
# XU LY TOAN BO BO DU LIEU
# ============================================================

def process_dataset(data_dir, output_dir):
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Khong tim thay thu muc du lieu: {data_dir}"
        )

    # Kiem tra day du bon thu muc nhan.
    missing_classes = [
        name for name in CLASS_NAMES
        if not (data_dir / name).is_dir()
    ]

    if missing_classes:
        raise FileNotFoundError(
            "Thieu thu muc nhan: "
            + ", ".join(missing_classes)
            + f"\nThu muc du lieu dang dung: {data_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    features = []
    labels = []
    file_paths = []
    original_durations = []
    original_sample_rates = []

    failed_files = []

    for label_id, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        wav_files = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() == ".wav"
        )

        print(f"\n[{class_name}] Tim thay {len(wav_files)} tep WAV")

        accepted = 0

        for wav_path in wav_files:
            try:
                audio, original_sr, duration = load_audio(wav_path)
                audio = fix_audio_length(audio)
                mfcc = extract_mfcc(audio)

                features.append(mfcc)
                labels.append(label_id)

                file_paths.append(
                    wav_path.relative_to(data_dir).as_posix()
                )
                original_durations.append(duration)
                original_sample_rates.append(original_sr)

                accepted += 1

            except Exception as exc:
                failed_files.append(
                    (str(wav_path), str(exc))
                )
                print(f"  LOI: {wav_path.name}: {exc}")

        print(f"[{class_name}] Xu ly thanh cong: {accepted}")

    if not features:
        raise RuntimeError("Khong co tep nao duoc xu ly thanh cong.")

    # Tat ca waveform da co cung do dai, nen MFCC phai cung kich thuoc.
    shapes = {item.shape for item in features}

    if len(shapes) != 1:
        raise RuntimeError(
            f"Kich thuoc MFCC khong dong nhat: {shapes}"
        )

    X = np.stack(features).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    # Khong chuan hoa z-score o buoc nay.
    # Neu can, mean/std se duoc tinh tren TRAIN SET sau khi chia du lieu.
    output_file = output_dir / "mfcc_dataset.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        class_names=np.asarray(CLASS_NAMES),
        file_paths=np.asarray(file_paths),
        original_durations=np.asarray(
            original_durations, dtype=np.float32
        ),
        original_sample_rates=np.asarray(
            original_sample_rates, dtype=np.int32
        ),
        sample_rate=np.asarray(SAMPLE_RATE),
        n_mfcc=np.asarray(N_MFCC),
        n_fft=np.asarray(N_FFT),
        hop_length=np.asarray(HOP_LENGTH),
    )

    print("\n" + "=" * 60)
    print("KET QUA TIEN XU LY")
    print("=" * 60)
    print(f"So mau thanh cong: {len(X)}")
    print(f"Kich thuoc X: {X.shape}")
    print(f"Kieu du lieu X: {X.dtype}")
    print(f"Kich thuoc y: {y.shape}")
    print(f"So tep loi: {len(failed_files)}")
    print(f"File ket qua: {output_file}")

    print("\nPhan bo mau sau xu ly:")
    for label_id, class_name in enumerate(CLASS_NAMES):
        count = int(np.sum(y == label_id))
        print(f"  {class_name:10s}: {count}")

    if len(original_durations):
        durations = np.asarray(original_durations)
        print("\nThoi luong WAV ban dau:")
        print(f"  Min:    {durations.min():.3f} giay")
        print(f"  Median: {np.median(durations):.3f} giay")
        print(f"  Max:    {durations.max():.3f} giay")

    if failed_files:
        print("\nDanh sach tep loi da duoc in trong qua trinh xu ly.")
        print("Hay kiem tra cac tep loi truoc khi huan luyen.")

    return X, y


# ============================================================
# CHAY CHUONG TRINH
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Tien xu ly WAV va trich xuat MFCC cho TinyML."
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="dataset_clean",
        help="Thu muc chua bon thu muc nhan.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="processed",
        help="Thu muc luu ket qua MFCC.",
    )

    args = parser.parse_args()

    process_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
