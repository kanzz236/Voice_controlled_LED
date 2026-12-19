/* KIEM TRA NHANH tren chip, KHONG can mic. Chay 2 phep thu roi in PASS/FAIL qua UART (printk):
 *   A) chuoi DSP: kTestAudio -> MFCC -> CMVN -> int8  so voi kExpectedInputQ (Python)   [kiem tra FFT/MFCC tren chip]
 *   B) mo hinh:   kExpectedInputQ -> TFLM -> xac suat  so voi kExpectedProbs (TFLite PC) [kiem tra TFLM + model]
 * Bat bang: west build ... -- -DKWS_SMOKE_TEST=ON */
#include <stdlib.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "inference.h"
#include "kws_features.h"
#include "model_params.h"
#include "test_vector.h"
#include "chain_expected.h"

static features_t g_feats;

int main(void)
{
    int fails = 0;
    printk("\r\n=== KWS smoke test ===\r\n");

    if (inference_init() < 0) {
        printk("FAIL: inference_init (xem log: arena / op / kieu du lieu)\r\n");
        return 1;
    }

    /* ---- A) DSP ---- */
    features_init(&g_feats);
    uint32_t t0 = k_cycle_get_32();
    int frames = 0;
    for (int pos = 0; pos < 16000;) {
        int n = (16000 - pos) < 256 ? (16000 - pos) : 256;
        frames += features_push(&g_feats, &kTestAudio[pos], n);
        pos += n;
    }
    int8_t q[MODEL_N_FRAMES * MODEL_N_MFCC];
    features_make_input(&g_feats, q);
    uint32_t dsp_us = k_cyc_to_us_floor32(k_cycle_get_32() - t0);

    int same = 0, off1 = 0, big = 0;
    for (int i = 0; i < MODEL_N_FRAMES * MODEL_N_MFCC; i++) {
        int d = abs((int)q[i] - (int)kExpectedInputQ[i]);
        if (d == 0) same++; else if (d == 1) off1++; else big++;
    }
    printk("[A] DSP: %d khung (mong doi %d), %u us cho 1 s am thanh\r\n", frames, MFCC_N_FRAMES, (unsigned)dsp_us);
    printk("    input int8: giong %d, lech 1: %d, lech >1: %d / %d\r\n", same, off1, big, MODEL_N_FRAMES * MODEL_N_MFCC);
    int a_ok = (frames == MFCC_N_FRAMES) && big == 0 && off1 < 20;
    printk("    => %s\r\n", a_ok ? "PASS" : "FAIL");
    fails += !a_ok;

    /* ---- B) Mo hinh ---- */
    float probs[MODEL_N_CLASSES];
    t0 = k_cycle_get_32();
    int rc = inference_run(kExpectedInputQ, probs);
    uint32_t inf_us = k_cyc_to_us_floor32(k_cycle_get_32() - t0);
    int maxdiff_milli = 0;
    if (rc == 0) {
        for (int i = 0; i < MODEL_N_CLASSES; i++) {
            int d = abs((int)(probs[i] * 1000.0f) - (int)(kExpectedProbs[i] * 1000.0f));
            if (d > maxdiff_milli) maxdiff_milli = d;
            printk("    p[%d] = %d / 1000  (mong doi %d)\r\n", i, (int)(probs[i] * 1000.0f), (int)(kExpectedProbs[i] * 1000.0f));
        }
    }
    printk("[B] Mo hinh: suy luan %u us, lech xac suat lon nhat %d/1000\r\n", (unsigned)inf_us, maxdiff_milli);
    int b_ok = (rc == 0) && maxdiff_milli <= 30;
    printk("    => %s\r\n", b_ok ? "PASS" : "FAIL");
    fails += !b_ok;

    printk("\r\n%s\r\n", fails ? "TONG: CO LOI" : "TONG: TAT CA PASS - co the sang buoc mic/I2S");
#ifdef KWS_HOST_STUB
    return fails;
#else
    while (1) {
        k_sleep(K_SECONDS(1));
    }
    return 0;
#endif
}
