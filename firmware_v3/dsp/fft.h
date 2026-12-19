#pragma once
/* Pho cong suat |FFT|^2 cua 512 mau thuc -> 257 bin. Hai backend:
 *   fft_portable.c : C thuan (kiem tra tren PC, hoac chip khong co CMSIS-DSP)
 *   fft_cmsis.c    : CMSIS-DSP arm_rfft_fast_f32 (dung tren nRF52840, bat bang -DUSE_CMSIS_DSP)
 * Luu y: `in` co the bi ghi de (CMSIS arm_rfft_fast_f32 ghi de bo dem dau vao). */
#include "mfcc_tables.h"

void fft_init(void);
void fft_power_spectrum(float *in /* MFCC_N_FFT */, float *power /* MFCC_N_BINS */);
