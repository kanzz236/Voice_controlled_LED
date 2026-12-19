/* Xu ly khoi am thanh tho (stereo, khung ~32 kHz) -> mono int16 @ 16 kHz.
 * v2: them bo loc chan DC (mic INMP441 troi DC +-2000 sau moi lan khoi dong I2S).
 * CHUA BIEN DICH tren phan cung o day. */
#include "audio_process.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Bo loc chan DC bac 1 (high-pass, fc ~12 Hz o 16 kHz):  y[n] = x[n] - x[n-1] + R * y[n-1],  R = 0.995 (Q15).
 * Dat 0 de tat. Tan so cat rat thap nen khong lam doi dac trung MFCC/mel (CMN luc train cung bo DC). */
#ifndef AUDIO_PROC_DC_BLOCK
#define AUDIO_PROC_DC_BLOCK 1
#endif
#define DC_R_Q15 32604          /* 0.995 * 32768 */

static int32_t s_dc_x1;
static int32_t s_dc_y1;                 /* Q8 */

void audio_proc_init(audio_proc_t *s, int default_use_left)
{
    memset(s, 0, sizeof(*s));
    s->use_left = default_use_left;
    s_dc_x1 = 0;
    s_dc_y1 = 0;
}

void audio_proc_block(audio_proc_t *s, const int16_t *f, int16_t *dst)
{
    int64_t sl = 0, sr = 0;
    for (int i = 0; i < AUDIO_PROC_FRAMES; i++) {
        int32_t l = f[2 * i], r = f[2 * i + 1];
        sl += (int64_t)l * l;
        sr += (int64_t)r * r;
    }
    s->rms_l = (int)sqrtf((float)(sl / AUDIO_PROC_FRAMES));
    s->rms_r = (int)sqrtf((float)(sr / AUDIO_PROC_FRAMES));

    /* ~3 s dau: chon kenh co mic that (kenh con lai troi noi/ nhieu lon) va pha giam mau 2:1.
     * Cac khoi ngay sau khi (khoi dong lai) I2S da bi audio_i2s_zephyr.c bo qua, nen khong lam sai quyet dinh nay. */
    if (!s->decided) {
        for (int i = 0; i + 1 < AUDIO_PROC_FRAMES; i++) {
            int32_t dl = abs((int)f[2 * i] - (int)f[2 * (i + 1)]);
            int32_t dr = abs((int)f[2 * i + 1] - (int)f[2 * (i + 1) + 1]);
            if (i & 1) {
                s->dl1 += dl;
                s->dr1 += dr;
            } else {
                s->dl0 += dl;
                s->dr0 += dr;
            }
        }
        s->acc_l += sl;
        s->acc_r += sr;
        if (++s->nblk >= AUDIO_PROC_AUTO_BLOCKS) {
            double rl = sqrt((double)s->acc_l / ((double)s->nblk * AUDIO_PROC_FRAMES));
            double rr = sqrt((double)s->acc_r / ((double)s->nblk * AUDIO_PROC_FRAMES));
            if (rl > 3.0 * rr) {
                s->use_left = 0;
            } else if (rr > 3.0 * rl) {
                s->use_left = 1;
            }
            int64_t d0 = s->use_left ? s->dl0 : s->dr0;
            int64_t d1 = s->use_left ? s->dl1 : s->dr1;
            s->phase = (d1 < d0) ? 1 : 0;
            s->decided = true;
        }
    }

    const int c = s->use_left ? 0 : 1;
    const int ph = s->phase;
#if AUDIO_PROC_DC_BLOCK
    /* Trang thai y giu o Q8 (them 8 bit le): neu chi dung so nguyen 16 bit thi bo loc co "vung chet" ~ +-100 LSB
     * (DC nho hon muc nay khong bi xoa het khi im lang). */
    int32_t x1 = s_dc_x1;
    int32_t y1q = s_dc_y1;
    for (int k = 0; k < AUDIO_PROC_OUT_SAMPLES; k++) {
        int32_t x = f[2 * (2 * k + ph) + c];
        int32_t yq = ((x - x1) << 8) + (int32_t)(((int64_t)y1q * DC_R_Q15 + (1 << 14)) >> 15);
        if (yq > (32767 * 256)) {
            yq = 32767 * 256;
        } else if (yq < (-32768 * 256)) {
            yq = -32768 * 256;
        }
        x1 = x;
        y1q = yq;
        dst[k] = (int16_t)((yq + 128) >> 8);
    }
    s_dc_x1 = x1;
    s_dc_y1 = y1q;
#else
    for (int k = 0; k < AUDIO_PROC_OUT_SAMPLES; k++) {
        dst[k] = f[2 * (2 * k + ph) + c];
    }
#endif
}
