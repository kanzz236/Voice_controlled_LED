#pragma once
#include <stdint.h>

#define AUDIO_BLOCK_SAMPLES 256     /* 16 ms @ 16 kHz = 1 hop MFCC */

/* audio_init chi CAU HINH I2S; audio_start moi bat dau chay (goi ngay truoc vong lap doc, sau khi khoi tao xong). */
int audio_init(void);
int audio_start(void);
/* Cho (chan) den khi co du AUDIO_BLOCK_SAMPLES mau mono int16, tra ve 0 neu OK. */
int audio_read_block(int16_t *dst);
/* Chan doan: RMS rieng cua kenh trai/phai o khoi gan nhat va kenh dang dung (1 = trai). */
void audio_channel_info(int *rms_l, int *rms_r, int *use_left);