#include "mfcc.h"
#include "fft.h"
#include <math.h>

static float s_buf[MFCC_N_FFT];
static float s_power[MFCC_N_BINS];
static uint16_t s_mel_off[MFCC_N_MELS];

void mfcc_init(void)
{
    fft_init();
    uint16_t off = 0;
    for (int m = 0; m < MFCC_N_MELS; m++) {
        s_mel_off[m] = off;
        off = (uint16_t)(off + kMelLen[m]);
    }
}

void mfcc_logmel(const int16_t *x, float *logmel)
{
    for (int n = 0; n < MFCC_N_FFT; n++) {
        s_buf[n] = ((float)x[n] * (1.0f / 32768.0f)) * kMfccHann[n];
    }
    fft_power_spectrum(s_buf, s_power);

    for (int m = 0; m < MFCC_N_MELS; m++) {
        const float *w = &kMelWeights[s_mel_off[m]];
        const float *p = &s_power[kMelStart[m]];
        float acc = 0.0f;
        for (int k = 0; k < kMelLen[m]; k++) {
            acc += w[k] * p[k];
        }
        logmel[m] = 10.0f * log10f(fmaxf(acc, MFCC_LOG_EPS));
    }
}

void mfcc_dct(const float *logmel, float floor_db, float *out)
{
    float clipped[MFCC_N_MELS];
    for (int m = 0; m < MFCC_N_MELS; m++) {
        clipped[m] = fmaxf(logmel[m], floor_db);
    }
    for (int c = 0; c < MFCC_N_MFCC; c++) {
        const float *d = &kMfccDct[c * MFCC_N_MELS];
        float acc = 0.0f;
        for (int m = 0; m < MFCC_N_MELS; m++) {
            acc += d[m] * clipped[m];
        }
        out[c] = acc;
    }
}
