"""Thu mau giong noi tu board (INMP441) va luu thanh WAV 16 kHz, 16-bit, mono.

Cai thu vien:   pip install pyserial numpy
Vi du:
  python record_wav.py --port COM5 --label TAT_DEN --speaker spk03 --dist 50 --count 30
  python record_wav.py --port COM5 --label unknown --speaker spk03 --dist 50 --tag tat --count 20
  python record_wav.py --port COM5 --tone 1000      # kiem tra tan so lay mau thuc
Tren Windows xem so COM trong Device Manager (Ports).

Moi lan thu 2 giay; script tu cat 1 giay quanh doan co nang luong cao nhat.
File luu: <out>/<label>/<label>_<speaker>_d<dist>[_<tag>]_<stt>.wav
Luu y: file luon duoc ghi voi tan so 16000 Hz, KHONG resample, de du lieu huan
luyen giong het nhung gi chip se thay luc chay that.
"""
import argparse
import math
import struct
import time
import wave
from pathlib import Path

import numpy as np
import serial

SAMPLE_RATE = 16000
CLIP = SAMPLE_RATE          # 1 giay
FRAME = 320                 # 20 ms
MAGICS = (b"SYNC", b"ERR!")


ERRNO_NAMES = {5: "EIO", 11: "EAGAIN", 12: "ENOMEM", 16: "EBUSY", 22: "EINVAL",
               88: "ENOSYS", 134: "ENOTSUP"}
STAGE_NAMES = {1: "i2s_configure", 2: "i2s_trigger(START)", 3: "i2s_read"}


def describe_board_error(value):
    """Giai ma ma loi tu board: giai_doan*1000 + errno (firmware moi) hoac -errno (firmware cu)."""
    if value < 0:
        return f"Board bao loi I2S, ma {value} (firmware cu: nap lai ban moi de biet chi tiet)."
    stage, code = divmod(value, 1000)
    name = ERRNO_NAMES.get(code, f"errno {code}")
    msg = f"Board bao loi I2S o buoc {STAGE_NAMES.get(stage, stage)}: {name} (ma {value})."
    if stage == 1:
        msg += " Tham so I2S bi tu choi: thu doi I2S_WORD_SIZE (24 <-> 16) trong main.c."
    elif stage == 2:
        msg += " Khong bat dau duoc I2S: kiem tra chan trong app.overlay co trung chan khac khong."
    elif stage == 3:
        msg += " I2S dung khi dang doc (tran bo dem hoac mat tin hieu clock)."
    return msg


def gain_hint(peak, target=12000):
    """Goi y chinh GAIN_SHIFT trong main.c: moi 1 don vi = x2 (6 dB) bien do."""
    if peak <= 0:
        return "peak = 0: khong co tin hieu (kiem tra day SD, nguon, L/R, MIC_SLOT)"
    delta = round(math.log2(target / peak))
    if delta >= 1:
        return f"goi y: GIAM GAIN_SHIFT di {delta} (~x{2 ** delta} to hon)"
    if delta <= -1:
        return f"goi y: TANG GAIN_SHIFT len {-delta} (nho di ~x{2 ** -delta})"
    return ""


def read_exact(ser, n, timeout=5.0):
    buf = bytearray()
    t0 = time.time()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if chunk:
            buf += chunk
            t0 = time.time()
        elif time.time() - t0 > timeout:
            raise TimeoutError("Board ngung gui du lieu giua chung.")
    return bytes(buf)


def record_once(ser):
    ser.reset_input_buffer()
    ser.write(b"R")
    window = b""
    t0 = time.time()
    while window not in MAGICS:
        b = ser.read(1)
        if b:
            window = (window + b)[-4:]
        if time.time() - t0 > 15:
            raise TimeoutError("Khong nhan duoc du lieu tu board (kiem tra cong COM, firmware).")
    (value,) = struct.unpack("<i", read_exact(ser, 4))
    if window == b"ERR!":
        raise RuntimeError(describe_board_error(value))
    if value <= 0 or value > 10 * SAMPLE_RATE:
        raise ValueError(f"So mau khong hop le: {value}")
    raw = read_exact(ser, value * 2)
    return np.frombuffer(raw, dtype="<i2").copy()


def crop_centered(x, length=CLIP):
    """Cat 'length' mau quanh trong tam nang luong (phan co tieng noi)."""
    if len(x) <= length:
        return np.pad(x, (0, length - len(x)))
    n = len(x) // FRAME
    f = x[: n * FRAME].astype(np.float64).reshape(n, FRAME)
    e = np.sqrt(np.mean(f ** 2, axis=1))
    w = np.where(e > 0.25 * e.max(), e, 0.0)
    if w.sum() <= 0:
        centre = len(x) / 2
    else:
        centre = float(np.sum((np.arange(n) * FRAME + FRAME / 2) * w) / w.sum())
    start = int(round(centre - length / 2))
    start = max(0, min(start, len(x) - length))
    return x[start:start + length]


def level_report(x):
    xf = x.astype(np.float64)
    peak = int(np.abs(xf).max())
    rms = float(np.sqrt(np.mean(xf ** 2)))
    return peak, rms


def save_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(x.astype("<i2").tobytes())


def next_index(folder, stem):
    return len(list(folder.glob(f"{stem}_*.wav"))) + 1


def check_rate(ser, tone_hz):
    print(f"Phat am {tone_hz} Hz (vd app tao tone tren dien thoai) gan mic roi nhan Enter.")
    input()
    x = record_once(ser).astype(np.float64)
    x = x[SAMPLE_RATE // 4: SAMPLE_RATE // 4 + SAMPLE_RATE]  # bo 0.25 s dau
    x = x * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x, n=len(x) * 8))
    k = int(np.argmax(spec[1:])) + 1
    if 1 <= k < len(spec) - 1:   # noi suy parabol
        a, b, c = np.log(spec[k - 1] + 1e-9), np.log(spec[k] + 1e-9), np.log(spec[k + 1] + 1e-9)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    peak_hz = k * SAMPLE_RATE / (len(x) * 8)
    est = SAMPLE_RATE * tone_hz / peak_hz
    print(f"Dinh pho thay duoc: {peak_hz:.1f} Hz  ->  tan so lay mau thuc uoc luong: {est:.0f} Hz")
    print(f"Lech so voi 16000 Hz: {100 * (est / SAMPLE_RATE - 1):+.2f} %")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--label", choices=["BAT_DEN", "TAT_DEN", "unknown", "Noise"])
    ap.add_argument("--speaker", default="spk01")
    ap.add_argument("--dist", type=int, default=30, help="khoang cach toi mic (cm)")
    ap.add_argument("--tag", default="", help="ghi chu cho tu unknown, vd tat, dat, bat")
    ap.add_argument("--count", type=int, default=20, help="so clip can giu lai")
    ap.add_argument("--out", default="dataset_1s")
    ap.add_argument("--tone", type=float, default=0, help="che do do tan so lay mau (Hz)")
    args = ap.parse_args()

    ser = serial.Serial(args.port, 921600, timeout=0.5)
    time.sleep(0.5)

    if args.tone:
        check_rate(ser, args.tone)
        return
    if not args.label:
        ap.error("can --label (hoac dung --tone de kiem tra tan so)")

    folder = Path(args.out) / args.label
    stem = f"{args.label}_{args.speaker}_d{args.dist}" + (f"_{args.tag}" if args.tag else "")
    kept = 0
    print(f"Thu {args.count} clip cho '{args.label}' -> {folder}")
    print("Nhan Enter, doi 0,5 giay roi noi. Go 'q' + Enter de thoat.\n")

    while kept < args.count:
        if input(f"[{kept}/{args.count}] Enter de thu: ").strip().lower() == "q":
            break
        x = record_once(ser)
        peak, rms = level_report(x)
        clip = crop_centered(x)
        cpeak, crms = level_report(clip)
        warn = ""
        if cpeak >= 32000:
            warn = "  <-- BI CLIP, giam gain (tang GAIN_SHIFT) hoac noi xa mic hon"
        elif cpeak < 4000 and args.label != "Noise":
            warn = "  <-- NHO (nen ~5000-25000)"
        print(f"    peak={cpeak}  rms={crms:.0f}{warn}")
        if args.label != "Noise" and (cpeak < 4000 or cpeak >= 30000):
            print(f"    {gain_hint(cpeak)}")
        ans = input("    Enter = giu, n = bo: ").strip().lower()
        if ans == "n":
            continue
        idx = next_index(folder, stem)
        save_wav(folder / f"{stem}_{idx:04d}.wav", clip)
        kept += 1
    print(f"Xong, da luu {kept} clip.")


if __name__ == "__main__":
    main()