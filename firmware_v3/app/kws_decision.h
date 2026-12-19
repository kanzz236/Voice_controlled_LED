#pragma once
/* Quyet dinh kich hoat tu xac suat cua nhieu lan suy luan lien tiep.
 * Thu tu lop: 0 BAT_DEN, 1 TAT_DEN, 2 unknown, 3 Noise. */
#define KWS_N_CLASSES 4
#define KWS_MAX_WINDOW 8

typedef enum { KWS_NONE = 0, KWS_BAT = 1, KWS_TAT = 2 } kws_event_t;

typedef struct {
    float thr_bat;          /* xac suat TB toi thieu de kich hoat BAT */
    float thr_tat;
    int window;             /* so lan suy luan lay trung binh (<= KWS_MAX_WINDOW) */
    int refractory;         /* so lan suy luan bo qua sau moi lan kich hoat */
} kws_cfg_t;

typedef struct {
    kws_cfg_t cfg;
    float hist[KWS_MAX_WINDOW][KWS_N_CLASSES];
    int n, head, cooldown;
} kws_state_t;

void kws_init(kws_state_t *s, const kws_cfg_t *cfg);
kws_event_t kws_update(kws_state_t *s, const float probs[KWS_N_CLASSES]);
