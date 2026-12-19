#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "mfcc_tables.h"
typedef struct {
 int16_t ring[16000];
 int pos, count;
} features_t;
void features_init(features_t *f);
int features_push(features_t *f,const int16_t *s,int n);
bool features_ready(const features_t *f);
void features_make_input(const features_t *f,int8_t *dst);
