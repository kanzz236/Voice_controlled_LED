#pragma once
/* Xu ly khoi am thanh tho tu I2S (thuan C, kiem tra duoc tren PC).
 * INMP441 lay mau o SCK/64. Cho nRF chay khung 2x (~32 kHz, 16 bit x 2 kenh -> SCK = 1.024 MHz) thi mic lay mau dung
 * 16 kHz va moi mau xuat hien 2 lan lien tiep trong luong 32 kHz. Module nay:
 *   - chon kenh YEN hon (kenh con lai cua INMP441 tha noi = nhieu ngau nhien)
 *   - tim pha cua cap mau lap (chan/le) roi giam 2:1 lay 1 mau moi cap -> 16 kHz that */
#include <stdbool.h>
#include <stdint.h>

#define AUDIO_PROC_OUT_SAMPLES 256                         /* mau 16 kHz moi khoi (16 ms) */
#define AUDIO_PROC_FRAMES (AUDIO_PROC_OUT_SAMPLES * 2)     /* khung stereo moi khoi o toc do ~32 kHz */
#define AUDIO_PROC_AUTO_BLOCKS 188                         /* ~3 s dau de quyet dinh kenh + pha */

typedef struct {
    int use_left;
    int phase;                       /* 0: cap lap la (2k, 2k+1); 1: la (2k+1, 2k+2) */
    bool decided;
    int nblk;
    int64_t acc_l, acc_r;            /* tong binh phuong */
    int64_t dl0, dl1, dr0, dr1;      /* tong |chenh lech| giua mau ke nhau (pha 0 / pha 1) */
    int rms_l, rms_r;                /* RMS khoi gan nhat */
} audio_proc_t;

void audio_proc_init(audio_proc_t *s, int default_use_left);
/* frames: AUDIO_PROC_FRAMES khung stereo xen ke int16 (L, R, L, R, ...); dst: AUDIO_PROC_OUT_SAMPLES mau mono. */
void audio_proc_block(audio_proc_t *s, const int16_t *frames, int16_t *dst);
