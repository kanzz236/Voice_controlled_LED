#include "kws_decision.h"
#include <string.h>

void kws_init(kws_state_t *s, const kws_cfg_t *cfg)
{
    memset(s, 0, sizeof(*s));
    s->cfg = *cfg;
    if (s->cfg.window < 1) s->cfg.window = 1;
    if (s->cfg.window > KWS_MAX_WINDOW) s->cfg.window = KWS_MAX_WINDOW;
}

kws_event_t kws_update(kws_state_t *s, const float p[KWS_N_CLASSES])
{
    if (s->cooldown > 0) {
        s->cooldown--;
        return KWS_NONE;
    }
    memcpy(s->hist[s->head], p, sizeof(float) * KWS_N_CLASSES);
    s->head = (s->head + 1) % s->cfg.window;
    if (s->n < s->cfg.window) {
        s->n++;
    }
    if (s->n < s->cfg.window) {
        return KWS_NONE;
    }

    float avg[KWS_N_CLASSES] = {0};
    for (int i = 0; i < s->cfg.window; i++) {
        for (int c = 0; c < KWS_N_CLASSES; c++) {
            avg[c] += s->hist[i][c];
        }
    }
    int best = 0;
    for (int c = 0; c < KWS_N_CLASSES; c++) {
        avg[c] /= (float)s->cfg.window;
        if (avg[c] > avg[best]) best = c;
    }

    kws_event_t ev = KWS_NONE;
    if (best == 0 && avg[0] >= s->cfg.thr_bat) ev = KWS_BAT;
    if (best == 1 && avg[1] >= s->cfg.thr_tat) ev = KWS_TAT;
    if (ev != KWS_NONE) {
        s->cooldown = s->cfg.refractory;
        s->n = 0;
        s->head = 0;
    }
    return ev;
}
