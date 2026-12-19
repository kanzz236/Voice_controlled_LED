/* Boc TensorFlow Lite Micro. CHUA BIEN DICH o day.
 * 5 op that cua mo hinh (theo export_tflm.py): Conv2D, DepthwiseConv2D, FullyConnected, Mean, Softmax.
 * Ham tao MicroInterpreter khac nhau giua cac ban TFLM: ban cu can them ErrorReporter o tham so thu 4.
 *
 * v2:
 *  - arena 48 KB -> 24 KB (log cu: dung 18036 byte). Neu in "AllocateTensors that bai" thi tang kArenaSize.
 *  - kiem tra ket qua dang ky op va kieu/kich thuoc dau ra (tranh doc ngoai bo nho).
 *  - inference_init() goi lai nhieu lan van an toan.
 *
 * TOC DO (log cu: 1,24 s/lan, benchmark 188 ms/trieu MAC): chu yeu do BUILD, khong chi do mo hinh. Kiem tra prj.conf:
 *   CONFIG_SPEED_OPTIMIZATIONS=y        (Zephyr mac dinh -Os, cham hon -O2 ro ret)
 *   bat kernel CMSIS-NN cho TFLM         (tim "CMSIS" trong menuconfig/module tflite-micro cua SDK; Cortex-M4 co lenh SIMD)
 * Muc tieu: < 300 ms/lan. Khi dat, dat KWS_FAST_INFER 1 trong main.c. */
#include <string.h>
#include <zephyr/kernel.h>
#include "kws_log.h"

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "inference.h"
#include "kws_model_data.h"
#include "model_params.h"

LOG_MODULE_REGISTER(inference, LOG_LEVEL_INF);

namespace {
constexpr int kArenaSize = 24 * 1024;   /* xem "arena dung" trong log khi khoi dong roi chinh lai (chua ~30% du phong) */
alignas(16) uint8_t g_arena[kArenaSize];
tflite::MicroMutableOpResolver<5> g_resolver;
tflite::MicroInterpreter *g_interp = nullptr;
TfLiteTensor *g_in = nullptr;
TfLiteTensor *g_out = nullptr;
}  // namespace

extern "C" int inference_init(void)
{
    if (g_interp != nullptr) {
        return 0;
    }
    const tflite::Model *model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        LOG_ERR("Phien ban schema model %u khac %d", (unsigned)model->version(), TFLITE_SCHEMA_VERSION);
        return -1;
    }
    bool ops_ok = true;
    ops_ok &= (g_resolver.AddConv2D() == kTfLiteOk);
    ops_ok &= (g_resolver.AddDepthwiseConv2D() == kTfLiteOk);
    ops_ok &= (g_resolver.AddFullyConnected() == kTfLiteOk);
    ops_ok &= (g_resolver.AddMean() == kTfLiteOk);
    ops_ok &= (g_resolver.AddSoftmax() == kTfLiteOk);
    if (!ops_ok) {
        LOG_ERR("Dang ky op that bai (tang kho MicroMutableOpResolver<N>?)");
        return -4;
    }

    static tflite::MicroInterpreter interp(model, g_resolver, g_arena, kArenaSize);
    if (interp.AllocateTensors() != kTfLiteOk) {
        LOG_ERR("AllocateTensors that bai (tang kArenaSize? hoac thieu op trong mo hinh)");
        return -2;
    }
    g_in = interp.input(0);
    g_out = interp.output(0);
    if (g_in->type != kTfLiteInt8 || g_in->bytes != (size_t)(MODEL_N_FRAMES * MODEL_N_MFCC)) {
        LOG_ERR("Dau vao khong khop: type=%d bytes=%u", (int)g_in->type, (unsigned)g_in->bytes);
        return -3;
    }
    if (g_out->type != kTfLiteInt8 || g_out->bytes < (size_t)MODEL_N_CLASSES) {
        LOG_ERR("Dau ra khong khop: type=%d bytes=%u", (int)g_out->type, (unsigned)g_out->bytes);
        return -5;
    }
    g_interp = &interp;
    LOG_INF("TFLM san sang. arena dung %u / %d byte", (unsigned)interp.arena_used_bytes(), kArenaSize);
    return 0;
}

extern "C" int inference_run(const int8_t *in, float *probs)
{
    if (g_interp == nullptr) {
        return -2;
    }
    memcpy(g_in->data.int8, in, g_in->bytes);
    if (g_interp->Invoke() != kTfLiteOk) {
        return -1;
    }
    for (int i = 0; i < MODEL_N_CLASSES; i++) {
        probs[i] = ((int)g_out->data.int8[i] - kOutputZeroPoint) * kOutputScale;
    }
    return 0;
}
