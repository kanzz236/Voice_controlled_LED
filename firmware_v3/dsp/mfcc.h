#pragma once
#include <stdint.h>
#include "mfcc_tables.h"
void mfcc_init(void);
void mfcc_logmel(const int16_t *,float *);
void mfcc_dct(const float *,float,float *);
