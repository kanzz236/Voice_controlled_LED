// TU DONG SINH boi export_tflm.py
#pragma once

#define MODEL_N_FRAMES 63
#define MODEL_N_MFCC   13
#define MODEL_N_CLASSES 4
// Thu tu lop: 0 BAT_DEN, 1 TAT_DEN, 2 unknown, 3 Noise
static const char* const kClassNames[MODEL_N_CLASSES] = { "BAT_DEN", "TAT_DEN", "unknown", "Noise" };

// Chuoi tien xu ly tren chip: MFCC -> tru trung binh theo thoi gian cua 63 khung (CMVN) ->
//   (x - kNormMean[c]) / kNormStd[c] -> luong tu hoa int8: q = round(x / kInputScale) + kInputZeroPoint (cat -128..127)
static const float kNormMean[MODEL_N_MFCC] = {
    1.06089836e-07f, -1.08153841e-07f, -2.93416118e-08f, -1.30761635e-09f, 1.2774005e-08f, 4.40585596e-10f,
    -6.88340585e-09f, 1.29684983e-08f, -1.16943721e-09f, -3.01414138e-09f, 2.0739277e-09f, -2.53832866e-09f,
    -3.8184087e-09f,
};
static const float kNormStd[MODEL_N_MFCC] = {
    108.036049f, 32.682003f, 21.0918179f, 17.8897686f, 15.193326f, 14.4261389f,
    13.0892735f, 10.8599033f, 10.7697773f, 9.58262825f, 9.27864456f, 8.98860168f,
    8.73419476f,
};
static const float kInputScale = 0.0510175601f;
static const int   kInputZeroPoint = -1;
static const float kOutputScale = 0.00390625f;
static const int   kOutputZeroPoint = -128;
// xac suat = (out_q - kOutputZeroPoint) * kOutputScale
static const float kTriggerThreshold = 0.85f;   // chi kich hoat khi xac suat BAT/TAT >= nguong
