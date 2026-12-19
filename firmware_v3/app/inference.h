#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int inference_init(void);
/* in: MODEL_N_FRAMES*MODEL_N_MFCC int8; probs: MODEL_N_CLASSES float (da giai luong tu) */
int inference_run(const int8_t *in, float *probs);
#ifdef __cplusplus
}
#endif
