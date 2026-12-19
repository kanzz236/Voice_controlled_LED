"""Waveform augmentation preserving original relative paths and filenames."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import CLASS_NAMES, SAMPLE_RATE as SR, TARGET_SAMPLES as N


def load(path):
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return a.astype(np.float32)


def fix_len(a):
    if len(a) > N:
        s = (len(a) - N) // 2
        return a[s:s + N]
    if len(a) < N:
        m = N - len(a)
        return np.pad(a, (m // 2, m - m // 2))
    return a


def shift_wave(a, k):
    out = np.zeros_like(a)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out = a.copy()
    return out


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-8)


def augment_one(a, noise_bank, rng):
    if rng.rand() < 0.7:                                   # speed perturbation
        r = rng.uniform(0.88, 1.12)
        a = librosa.resample(a, orig_sr=SR, target_sr=int(round(SR / r)))
    if rng.rand() < 0.5:                                   # pitch shift
        a = librosa.effects.pitch_shift(a, sr=SR, n_steps=float(rng.uniform(-2.0, 2.0)))
    if rng.rand() < 0.4:                                   # tempo
        a = librosa.effects.time_stretch(a, rate=float(rng.uniform(0.9, 1.12)))
    a = fix_len(a).astype(np.float32)
    a = shift_wave(a, int(rng.uniform(-0.2, 0.2) * SR))   # dich thoi gian

    k = rng.randint(4)                                     # EQ / dac tinh mic
    if k == 0:
        a = signal.sosfilt(signal.butter(2, rng.uniform(100, 350), "highpass", fs=SR, output="sos"), a)
    elif k == 1:
        a = signal.sosfilt(signal.butter(2, rng.uniform(3500, 7000), "lowpass", fs=SR, output="sos"), a)
    elif k == 2:
        a = signal.lfilter([1.0, -rng.uniform(-0.3, 0.7)], [1.0], a)

    if rng.rand() < 0.4:                                   # reverb tong hop
        rt60 = rng.uniform(0.15, 0.6)
        n = int(rt60 * SR)
        t = np.arange(n) / SR
        rir = rng.randn(n) * np.exp(-6.9 * t / rt60)
        rir[0] = 1.0
        wet = signal.fftconvolve(a, rir)[:len(a)]
        wet *= rms(a) / rms(wet)
        w = rng.uniform(0.2, 0.6)
        a = (1 - w) * a + w * wet

    if rng.rand() < 0.8:                                   # tieng on
        if noise_bank:
            nz = noise_bank[rng.randint(len(noise_bank))]
            s = rng.randint(0, max(len(nz) - N, 0) + 1)
            nz = fix_len(nz[s:s + N])
        else:
            nz = rng.randn(N).astype(np.float32)
        snr = rng.uniform(5, 25)
        a = a + nz * (rms(a) / (rms(nz) * 10 ** (snr / 20)))

    peak = float(np.max(np.abs(a)))
    if peak > 1e-6:
        a = a / peak * 0.9
    return np.clip(a, -1.0, 1.0).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset_1s")
    p.add_argument("--speakers", nargs="+", default=["spk01", "spk02", "spk03"])
    p.add_argument("--all-speakers", action="store_true",
                   help="augment tat ca clip goc trong cac lop da chon")
    p.add_argument("--labels", nargs="+", default=["BAT_DEN", "TAT_DEN", "unknown"])
    p.add_argument("--n", type=int, default=10, help="so ban augment moi clip goc")
    p.add_argument("--start-id", type=int, default=101)
    p.add_argument("--out-subdir", default="aug_wave")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    if args.n < 1:
        p.error("--n phai >= 1")
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        p.error(f"Khong tim thay: {data_dir}")
    rng = np.random.RandomState(args.seed)
    speakers = None if args.all_speakers else {s.lower() for s in args.speakers}

    noise_bank = []
    nd = data_dir / "Noise"
    if nd.is_dir():
        for f in sorted(nd.rglob("*.wav")):
            if "_aug_" not in f.name.lower():
                noise_bank.append(load(f))
    print(f"Ngan hang tieng on: {len(noise_bank)} clip" + ("" if noise_bank else " (dung nhieu trang)"))

    made = skipped = 0
    for label in args.labels:
        cdir = data_dir / label
        if not cdir.is_dir():
            print(f"Bo qua {label}: khong co thu muc")
            continue
        files = [f for f in sorted(cdir.rglob("*")) if f.is_file() and f.suffix.lower() == ".wav" and "_aug_" not in f.name.lower() and args.out_subdir not in f.relative_to(cdir).parts]
        sel = []
        for f in files:
            stem = re.sub(r"\s*\(\d+\)$", "", f.stem)
            sp = re.sub(r"^(?:BAT_DEN|TAT_DEN|unknown|Noise)[._]", "", stem, flags=re.I).lower()
            if speakers is None or sp in speakers:
                sel.append(f)
        who = "tat ca" if speakers is None else ", ".join(sorted(speakers))
        print(f"[{label}] {len(sel)} clip goc cua {who}")
        for f in sel:
            try:
                a = fix_len(load(f))
            except Exception as e:
                print(f"  LOI {f.name}: {e}")
                continue
            out_dir = f.parent / args.out_subdir
            out_dir.mkdir(exist_ok=True)
            base = f.stem
            for k in range(args.n):
                out = out_dir / f"{base}_aug_{args.start_id + k}.wav"
                if out.exists():
                    skipped += 1
                    continue
                sf.write(str(out), augment_one(a, noise_bank, rng), SR, subtype="PCM_16")
                made += 1
    print(f"\nDa tao {made} file, bo qua {skipped} file da ton tai.")
    print("Chay lai preprocessing.py de dua vao dataset (ten co '_aug_<n>' can kiem tra group_eval truoc khi train).")


if __name__ == "__main__":
    main()