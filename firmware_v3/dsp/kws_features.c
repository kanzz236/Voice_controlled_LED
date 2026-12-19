#include "kws_features.h"
#include "mfcc.h"
#include "model_params.h"
#include <math.h>
#include <string.h>
_Static_assert(MFCC_N_FRAMES == 63 && MODEL_N_FRAMES == 63 && MFCC_N_MELS == 128, "Generate V3 export first");
static float logs[MFCC_N_FRAMES][MFCC_N_MELS];
static float frames[MFCC_N_FRAMES][MFCC_N_MFCC];
static int16_t frame[MFCC_N_FFT];
void features_init(features_t *f){ memset(f,0,sizeof(*f)); mfcc_init(); }
int features_push(features_t *f,const int16_t *s,int n){
 int was=f->count;
 for(int i=0;i<n;i++){f->ring[f->pos]=s[i]; f->pos=(f->pos+1)%16000; if(f->count<16000)f->count++;}
 return was<16000 && f->count==16000 ? MFCC_N_FRAMES : 0;
}
bool features_ready(const features_t *f){return f->count==16000;}
void features_make_input(const features_t *f,int8_t *dst){
 float peak=-INFINITY, mean[MFCC_N_MFCC]={0};
 for(int t=0;t<MFCC_N_FRAMES;t++){
  for(int n=0;n<MFCC_N_FFT;n++){int i=t*MFCC_HOP+n-MFCC_N_FFT/2; frame[n]=(i<0||i>=16000)?0:f->ring[(f->pos+i)%16000];}
  mfcc_logmel(frame,logs[t]);
  for(int m=0;m<MFCC_N_MELS;m++)peak=fmaxf(peak,logs[t][m]);
 }
 for(int t=0;t<MFCC_N_FRAMES;t++){mfcc_dct(logs[t],peak-80.0f,frames[t]);for(int c=0;c<MFCC_N_MFCC;c++)mean[c]+=frames[t][c];}
 for(int c=0;c<MFCC_N_MFCC;c++)mean[c]/=MFCC_N_FRAMES;
 for(int t=0;t<MFCC_N_FRAMES;t++)for(int c=0;c<MFCC_N_MFCC;c++){
  float v=((frames[t][c]-mean[c])-kNormMean[c])/kNormStd[c];
  long q=lrintf(v/kInputScale+kInputZeroPoint);
  dst[t*MFCC_N_MFCC+c]=(int8_t)(q>127?127:q< -128?-128:q);
 }
}
