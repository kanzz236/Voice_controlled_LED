"""Xuat cac bang hang so MFCC cho firmware (C) + vector kiem tra.

Tao trong thu muc --out:
  mfcc_tables.h : cua so Hann, bo loc mel (dang thua: start/len/weights), ma tran DCT, cac hang so
  test_vector.h : 16000 mau int16 + MFCC tham chieu (63x13, truoc CMVN) de doi chieu voi code C tren chip

--selftest : tinh lai MFCC chi tu cac bang da xuat (dung cach firmware se lam, chi thay FFT bang numpy)
             va so voi mfcc_chip.mfcc -> chung minh bang dung.

    python training/src/export_c_tables.py --out export --wav dataset_1s/BAT_DEN/BAT_DEN_spk01_d30_0001.wav --selftest
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mfcc_chip as M


def c_float(v):
    """Hang float hop le trong C: phai co '.' hoac 'e' truoc hau to 'f' (0 -> 0.0f)."""
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "n" not in s:   # 'n' bao ve nan/inf (khong nen xuat hien)
        s += ".0"
    return s + "f"


def fmt_floats(arr, per_line=6):
    flat = np.asarray(arr, dtype=np.float32).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append("    " + ", ".join(c_float(v) for v in flat[i:i + per_line]) + ",")
    return "\n".join(lines)


def fmt_ints(arr, per_line=16):
    flat = np.asarray(arr).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append("    " + ", ".join(str(int(v)) for v in flat[i:i + per_line]) + ",")
    return "\n".join(lines)


def sparse_mel():
    fb = M.mel_filterbank()
    starts, lens, weights = [], [], []
    for m in range(fb.shape[0]):
        nz = np.nonzero(fb[m])[0]
        if len(nz) == 0:
            starts.append(0); lens.append(0)
            continue
        s, e = int(nz[0]), int(nz[-1]) + 1
        starts.append(s); lens.append(e - s)
        weights.extend(fb[m, s:e].tolist())
    return np.array(starts), np.array(lens), np.array(weights, dtype=np.float32)


def write_tables(out):
    starts, lens, weights = sparse_mel()
    dct = M.dct_matrix()
    win = M.hann_window()
    text = f"""// TU DONG SINH boi export_c_tables.py - khong sua tay.
// Dac trung: FFT {M.N_FFT}, hop {M.HOP}, {M.N_MELS} bo loc mel Slaney, power-to-dB, DCT-II truc chuan -> {M.N_MFCC} he so.
#pragma once
#include <stdint.h>

#define MFCC_SAMPLE_RATE {M.SR}
#define MFCC_N_FFT       {M.N_FFT}
#define MFCC_N_BINS      {M.N_FFT // 2 + 1}
#define MFCC_HOP         {M.HOP}
#define MFCC_N_MELS      {M.N_MELS}
#define MFCC_N_MFCC      {M.N_MFCC}
#define MFCC_N_FRAMES    {M.n_frames()}      // so khung cua 1 cua so 1 s ({M.SR} mau)
#define MFCC_LOG_EPS     {M.EPS:g}f
#define MFCC_MEL_WEIGHTS_LEN {len(weights)}

// Cua so Hann tuan hoan: w[n] = 0.5 - 0.5*cos(2*pi*n/N)
static const float kMfccHann[MFCC_N_FFT] = {{
{fmt_floats(win)}
}};

// Bo loc mel dang thua: bo loc m dung weights[off .. off+len), tren bin start[m] .. start[m]+len-1
static const uint16_t kMelStart[MFCC_N_MELS] = {{
{fmt_ints(starts)}
}};
static const uint16_t kMelLen[MFCC_N_MELS] = {{
{fmt_ints(lens)}
}};
static const float kMelWeights[MFCC_MEL_WEIGHTS_LEN] = {{
{fmt_floats(weights)}
}};

// DCT-II truc chuan, hang = he so (MFCC_N_MFCC), cot = bo loc mel (MFCC_N_MELS), luu theo hang
static const float kMfccDct[MFCC_N_MFCC * MFCC_N_MELS] = {{
{fmt_floats(dct)}
}};
"""
    (out / "mfcc_tables.h").write_text(text, encoding="utf-8")
    return starts, lens, weights, dct, win


def firmware_reference(audio_i16, starts, lens, weights, dct, win):
    """Tinh MFCC giong het cach firmware se lam (chi FFT dung numpy)."""
    a = np.pad(audio_i16.astype(np.float32) / 32768.0, (256,256))
    logs = []
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for t in range(M.n_frames(len(audio_i16))):
        spec = np.fft.rfft(a[t*M.HOP:t*M.HOP+M.N_FFT]*win)
        power = np.abs(spec)**2
        mel = [np.dot(weights[offs[m]:offs[m]+lens[m]], power[starts[m]:starts[m]+lens[m]]) for m in range(M.N_MELS)]
        logs.append(10*np.log10(np.maximum(mel, M.EPS)))
    logs = np.asarray(logs)
    return (np.maximum(logs, logs.max()-80) @ dct.T).astype(np.float32)


def load_audio_i16(path):
    import soundfile as sf
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != M.SR:
        raise ValueError(f"Can file {M.SR} Hz, nhan {sr} Hz")
    if len(a) >= M.SR:
        s = (len(a) - M.SR) // 2
        a = a[s:s + M.SR]
    else:
        a = np.pad(a, ((M.SR - len(a)) // 2, M.SR - len(a) - (M.SR - len(a)) // 2))
    return np.clip(np.round(a * 32768.0), -32768, 32767).astype(np.int16)


def get_test_audio(wav=None):
    """Am thanh kiem tra dung chung cho export_c_tables va export_tflm (cung --wav thi cung ket qua)."""
    if wav:
        return load_audio_i16(wav)
    t = np.arange(M.SR) / M.SR
    rng = np.random.RandomState(0)
    return (3000 * np.sin(2 * np.pi * 440 * t) * np.hanning(M.SR) + 30 * rng.randn(M.SR)).astype(np.int16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="export")
    p.add_argument("--wav", default=None, help="file WAV 16 kHz de tao vector kiem tra (khong co: tong hop)")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    starts, lens, weights, dct, win = write_tables(out)
    print(f"Da ghi {out / 'mfcc_tables.h'}  (mel: {len(weights)} trong so)")

    audio = get_test_audio(args.wav)

    ref = M.mfcc(audio.astype(np.float32) / 32768.0)
    tv = f"""// TU DONG SINH boi export_c_tables.py - vector kiem tra cho firmware.
// Dua kTestAudio vao ham MFCC tren chip; ket qua phai trung kTestMfcc (sai so < 1e-3 tuyet doi voi float32).
#pragma once
#include <stdint.h>

static const int16_t kTestAudio[{len(audio)}] = {{
{fmt_ints(audio)}
}};

// MFCC tham chieu (truoc CMVN va truoc z-score), {ref.shape[0]} khung x {ref.shape[1]} he so, luu theo khung.
static const float kTestMfcc[{ref.size}] = {{
{fmt_floats(ref)}
}};
"""
    (out / "test_vector.h").write_text(tv, encoding="utf-8")
    print(f"Da ghi {out / 'test_vector.h'}  (audio {len(audio)} mau, MFCC {ref.shape})")

    if args.selftest:
        fw = firmware_reference(audio, starts, lens, weights, dct, win)
        err = float(np.abs(fw - ref).max())
        assert err < 1e-3, err
        print(f"Selftest: |bang C - mfcc_chip| lon nhat = {err:.2e}  ->", "OK" if err < 1e-3 else "SAI!")


if __name__ == "__main__":
    main()
