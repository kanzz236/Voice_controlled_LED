import os
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

# Cấu hình đường dẫn và tham số
DATA_DIR = Path("dataset_1s")  # Thư mục chứa dataset gốc của mày
SAMPLE_RATE = 16000
TARGET_DURATION = 1.0  # Giây
TARGET_SAMPLES = int(SAMPLE_RATE * TARGET_DURATION)

def fix_length(audio):
    """Đưa waveform về đúng 1 giây (16000 mẫu) giống như preprocessing.py"""
    current_length = len(audio)
    if current_length > TARGET_SAMPLES:
        start = (current_length - TARGET_SAMPLES) // 2
        audio = audio[start:start + TARGET_SAMPLES]
    elif current_length < TARGET_SAMPLES:
        missing = TARGET_SAMPLES - current_length
        pad_left = missing // 2
        pad_right = missing - pad_left
        audio = np.pad(audio, (pad_left, pad_right), mode="constant", constant_values=0.0)
    return np.asarray(audio, dtype=np.float32)

def augment_audio(y, sr):
    augmented_samples = []

    # 1. Giữ nguyên bản gốc (đã chuẩn hóa chiều dài)
    augmented_samples.append(fix_length(y))

    # 2. Thay đổi Volume (To hơn / Nhỏ đi)
    for factor in [0.8, 1.2]:
        y_vol = y * factor
        augmented_samples.append(fix_length(y_vol))

    # 3. Pitch Shifting (Dịch cao độ +- 2 semitones)
    for n_steps in [-2.0, 2.0]:
        try:
            y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
            augmented_samples.append(fix_length(y_pitch))
        except Exception:
            pass

    # 4. Time Stretching (Tăng/giảm tốc độ 0.9x và 1.1x)
    for rate in [0.9, 1.1]:
        try:
            y_stretch = librosa.effects.time_stretch(y, rate=rate)
            augmented_samples.append(fix_length(y_stretch))
        except Exception:
            pass

    # 5. Thêm nhiễu trắng Gaussian nhẹ
    for noise_level in [0.005, 0.01]:
        noise = np.random.normal(0, noise_level, len(y))
        y_noise = y + noise
        augmented_samples.append(fix_length(y_noise))

    return augmented_samples

def main():
    if not DATA_DIR.is_dir():
        print(f"Không tìm thấy thư mục: {DATA_DIR}")
        return

    print("Bắt đầu quá trình sinh dữ liệu tăng cường (Data Augmentation)...")
    
    classes = [d.name for d in DATA_DIR.iterdir() if d.is_dir()]
    
    for class_name in classes:
        class_dir = DATA_DIR / class_name
        wav_files = list(class_dir.glob("*.wav"))
        print(f"\nĐang xử lý class: [{class_name}] - Tìm thấy {len(wav_files)} file gốc.")

        count_generated = 0
        for wav_path in wav_files:
            # Bỏ qua nếu là file sinh ra từ lần chạy trước để tránh nhân bội vô tận (nếu tên có chứa _aug)
            if "_aug_" in wav_path.name:
                continue

            try:
                y, sr = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
                
                # Tạo ra các biến thể
                variants = augment_audio(y, sr)

                # Lưu các biến thể mới vào chính thư mục class đó
                for idx, var_audio in enumerate(variants[1:], start=1):  # Bỏ qua phần tử 0 vì là bản gốc
                    new_filename = f"{wav_path.stem}_aug_{idx}{wav_path.suffix}"
                    new_filepath = class_dir / new_filename
                    
                    # Chỉ lưu nếu chưa tồn tại
                    if not new_filepath.exists():
                        sf.write(str(new_filepath), var_audio, SAMPLE_RATE)
                        count_generated += 1

            except Exception as e:
                print(f"  Lỗi với file {wav_path.name}: {e}")

        print(f"-> Đã sinh thêm thành công {count_generated} file cho class {class_name}.")

    print("\nHoàn tất! Giờ mày có thể chạy lại preprocessing.py để nạp tập dữ liệu mới lớn gấp nhiều lần.")

if __name__ == "__main__":
    main()