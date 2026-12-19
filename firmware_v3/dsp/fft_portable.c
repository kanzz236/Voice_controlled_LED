#ifndef USE_CMSIS_DSP
#include "fft.h"
#include <math.h>

/* FFT radix-2 theo thoi gian, N = 512, dau vao thuc. De doc, khong toi uu (chi dung kiem tra/du phong). */
static float s_cos[MFCC_N_FFT / 2];
static float s_sin[MFCC_N_FFT / 2];
static float s_re[MFCC_N_FFT];
static float s_im[MFCC_N_FFT];
static int s_ready;

void fft_init(void)
{
    const double two_pi = 6.283185307179586476925286766559;
    for (int k = 0; k < MFCC_N_FFT / 2; k++) {
        s_cos[k] = (float)cos(two_pi * k / MFCC_N_FFT);
        s_sin[k] = (float)-sin(two_pi * k / MFCC_N_FFT);
    }
    s_ready = 1;
}

void fft_power_spectrum(float *in, float *power)
{
    if (!s_ready) {
        fft_init();
    }
    const int n = MFCC_N_FFT;
    /* dao bit */
    int j = 0;
    for (int i = 0; i < n; i++) {
        s_re[i] = in[j];
        s_im[i] = 0.0f;
        int bit = n >> 1;
        while (bit && (j & bit)) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
    }
    /* sai phan ngoi */
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                float wr = s_cos[k * step], wi = s_sin[k * step];
                int a = i + k, b = a + half;
                float tr = s_re[b] * wr - s_im[b] * wi;
                float ti = s_re[b] * wi + s_im[b] * wr;
                s_re[b] = s_re[a] - tr;
                s_im[b] = s_im[a] - ti;
                s_re[a] += tr;
                s_im[a] += ti;
            }
        }
    }
    for (int k = 0; k < MFCC_N_BINS; k++) {
        power[k] = s_re[k] * s_re[k] + s_im[k] * s_im[k];
    }
}
#endif /* USE_CMSIS_DSP */
