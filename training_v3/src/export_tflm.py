"""Luong tu hoa int8 -> TFLite Micro + xuat header C cho firmware.

Doc model cuoi (train_final.py), tao representative dataset tu du lieu chip, convert int8 day du,
do muc khop float-vs-int8, roi ghi vao --out:
  model.tflite          file goc
  kws_model_data.h          mang C (g_model, g_model_len) cho TFLite Micro
  model_params.h        scale/zero-point vao-ra, mean/std chuan hoa, nguong, ten lop
  chain_expected.h      DAU RA MONG DOI cua ca chuoi (audio test -> MFCC -> CMVN -> z-score -> int8 -> model)
Dung cung --wav voi export_c_tables.py de test_vector.h va chain_expected.h cung mot am thanh.

    python training/src/export_tflm.py --out export --wav dataset_1s/BAT_DEN/BAT_DEN_spk01_d30_0001.wav
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mfcc_chip as M
from export_c_tables import get_test_audio, fmt_floats, fmt_ints, c_float


def cmvn(X):
    return (X - X.mean(axis=-2, keepdims=True)).astype(np.float32)


def quantize(x, scale, zp):
    return np.clip(np.round(x / scale + zp), -128, 127).astype(np.int8)


def run_int8(interp, q):
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    interp.set_tensor(i["index"], q)
    interp.invoke()
    return interp.get_tensor(o["index"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="training/models_full/v01_cmn/final_model.keras")
    p.add_argument("--norm", default="training/models_full/v01_cmn/normalization.npz")
    p.add_argument("--data-file", default="training/processed/mfcc_dataset.npz")
    p.add_argument("--out", default="export")
    p.add_argument("--n-rep", type=int, default=400)
    p.add_argument("--n-eval", type=int, default=1000)
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--wav", default=None)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(args.model, compile=False)
    nz = np.load(args.norm, allow_pickle=False)
    mean, std = nz["mean"].astype(np.float32), nz["std"].astype(np.float32)
    thr = args.threshold
    assert bool(nz["cmn"]), "Expected CMN model"
    names = [str(c) for c in nz["class_names"]]

    d = np.load(args.data_file, allow_pickle=False)
    X = cmvn(d["X"].astype(np.float32))                      # (N, T, 13)
    y = d["y"].astype(np.int64)
    Xn = (((X - mean) / std)[..., None]).astype(np.float32)  # (N, T, 13, 1)
    assert Xn.shape[1:] == tuple(model.input_shape[1:]) == (63,13,1)
    assert names == list(d["class_names"]) == ["BAT_DEN","TAT_DEN","unknown","Noise"]
    rng = np.random.RandomState(0)

    rep = Xn[rng.choice(len(Xn), size=min(args.n_rep, len(Xn)), replace=False)]

    def rep_gen():
        for i in range(len(rep)):
            yield [rep[i:i + 1]]

    def convert(conv):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        return conv.convert()

    try:
        tfl = convert(tf.lite.TFLiteConverter.from_keras_model(model))
    except Exception as e:                       # Keras 3 doi khi loi voi from_keras_model -> di qua SavedModel
        print(f"from_keras_model loi ({type(e).__name__}: {str(e)[:200]}) -> thu qua SavedModel")
        sm = out / "saved_model"
        model.export(str(sm))
        tfl = convert(tf.lite.TFLiteConverter.from_saved_model(str(sm)))
    (out / "model.tflite").write_bytes(tfl)

    interp = tf.lite.Interpreter(model_content=tfl)
    interp.allocate_tensors()
    in_scale, in_zp = interp.get_input_details()[0]["quantization"]
    out_scale, out_zp = interp.get_output_details()[0]["quantization"]
    print(f"Kich thuoc model: {len(tfl)} byte | vao scale={in_scale:.6g} zp={in_zp} | ra scale={out_scale:.6g} zp={out_zp}")
    try:
        ops = sorted({o["op_name"] for o in interp._get_ops_details()})
        print("Cac op can dang ky trong TFLM (MicroMutableOpResolver):", ", ".join(ops))
    except Exception:
        print("(khong liet ke duoc op; xem model.tflite bang Netron)")

    # ---- do muc khop float vs int8 ----
    ev = rng.choice(len(Xn), size=min(args.n_eval, len(Xn)), replace=False)
    pf = model.predict(Xn[ev], verbose=0)
    pi = np.zeros_like(pf)
    for k, i in enumerate(ev):
        o = run_int8(interp, quantize(Xn[i:i + 1], in_scale, in_zp))
        pi[k] = (o.astype(np.float32) - out_zp) * out_scale
    agree = float(np.mean(pf.argmax(1) == pi.argmax(1)))
    print(f"Khop nhan float vs int8: {agree:.3%} | sai lech xac suat TB: {np.abs(pf - pi).mean():.4f} "
          f"| acc float={np.mean(pf.argmax(1) == y[ev]):.3f} int8={np.mean(pi.argmax(1) == y[ev]):.3f} (tren du lieu train)")
    if agree < 0.97:
        print("CANH BAO: khop < 97% - xem xet tang so mau representative (--n-rep) hoac QAT.")

    # ---- kws_model_data.h ----
    data_lines = []
    for i in range(0, len(tfl), 12):
        data_lines.append("    " + ", ".join(f"0x{b:02x}" for b in tfl[i:i + 12]) + ",")
    (out / "kws_model_data.h").write_text(
        "// TU DONG SINH boi export_tflm.py\n#pragma once\n#include <stdint.h>\n\n"
        f"alignas(16) static const unsigned char g_model[{len(tfl)}] = {{\n" + "\n".join(data_lines) + "\n};\n"
        f"static const unsigned int g_model_len = {len(tfl)};\n", encoding="utf-8")

    # ---- model_params.h ----
    cls = ", ".join(f'"{n}"' for n in names)
    (out / "model_params.h").write_text(f"""// TU DONG SINH boi export_tflm.py
#pragma once

#define MODEL_N_FRAMES {X.shape[1]}
#define MODEL_N_MFCC   {X.shape[2]}
#define MODEL_N_CLASSES {len(names)}
// Thu tu lop: 0 BAT_DEN, 1 TAT_DEN, 2 unknown, 3 Noise
static const char* const kClassNames[MODEL_N_CLASSES] = {{ {cls} }};

// Chuoi tien xu ly tren chip: MFCC -> tru trung binh theo thoi gian cua 63 khung (CMVN) ->
//   (x - kNormMean[c]) / kNormStd[c] -> luong tu hoa int8: q = round(x / kInputScale) + kInputZeroPoint (cat -128..127)
static const float kNormMean[MODEL_N_MFCC] = {{
{fmt_floats(mean)}
}};
static const float kNormStd[MODEL_N_MFCC] = {{
{fmt_floats(std)}
}};
static const float kInputScale = {c_float(in_scale)};
static const int   kInputZeroPoint = {int(in_zp)};
static const float kOutputScale = {c_float(out_scale)};
static const int   kOutputZeroPoint = {int(out_zp)};
// xac suat = (out_q - kOutputZeroPoint) * kOutputScale
static const float kTriggerThreshold = {c_float(thr)};   // chi kich hoat khi xac suat BAT/TAT >= nguong
""", encoding="utf-8")

    # ---- chain_expected.h: audio -> ... -> ket qua mong doi ----
    audio = get_test_audio(args.wav)
    mf = M.mfcc(audio.astype(np.float32) / 32768.0)
    xin = ((cmvn(mf[None]) - mean) / std)[..., None].astype(np.float32)
    q = quantize(xin, in_scale, in_zp)
    oq = run_int8(interp, q)[0]
    probs = (oq.astype(np.float32) - out_zp) * out_scale
    (out / "chain_expected.h").write_text(f"""// TU DONG SINH boi export_tflm.py - ket qua mong doi cua ca chuoi cho kTestAudio (test_vector.h).
#pragma once
#include <stdint.h>

static const int8_t kExpectedInputQ[{q.size}] = {{
{fmt_ints(q)}
}};
static const int8_t kExpectedOutputQ[{len(oq)}] = {{ {", ".join(str(int(v)) for v in oq)} }};
static const float kExpectedProbs[{len(oq)}] = {{ {", ".join(c_float(v) for v in probs)} }};
""", encoding="utf-8")
    print("Am thanh test -> xac suat:", {n: round(float(v), 3) for n, v in zip(names, probs)})
    print(f"Da ghi vao {out}/: model.tflite, kws_model_data.h, model_params.h, chain_expected.h")


if __name__ == "__main__":
    main()