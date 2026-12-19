#ifdef USE_CMSIS_DSP
#include "fft.h"
#include <arm_math.h>

/* Backend CMSIS-DSP cho Cortex-M4F. CHUA kiem tra tren chip trong repo nay: xac nhan bang host_test
 * (backend portable) roi so sanh lai tren chip bang vector kiem tra (test_vector.h).
 * arm_rfft_fast_f32 tra ve: out[0] = Re(0), out[1] = Re(N/2), sau do cac cap (Re, Im) cua bin 1..N/2-1. */
static arm_rfft_fast_instance_f32 s_inst;
static float s_out[MFCC_N_FFT];

void fft_init(void)
{
    arm_rfft_fast_init_f32(&s_inst, MFCC_N_FFT);
}

void fft_power_spectrum(float *in, float *power)
{
    arm_rfft_fast_f32(&s_inst, in, s_out, 0);
    power[0] = s_out[0] * s_out[0];
    power[MFCC_N_FFT / 2] = s_out[1] * s_out[1];
    for (int k = 1; k < MFCC_N_FFT / 2; k++) {
        float re = s_out[2 * k], im = s_out[2 * k + 1];
        power[k] = re * re + im * im;
    }
}
#endif /* USE_CMSIS_DSP */
