/* Dieu khien LED bang giong noi: BAT_DEN -> sang, TAT_DEN -> tat. CHUA BIEN DICH o day.
 *
 * Luong (v2):
 *   [luong thu am, uu tien CAO, trong audio_i2s_zephyr.c]  doc I2S -> chon kenh/giam mau/chan DC -> hang doi
 *   [luong chinh]  lay khoi 16 ms tu hang doi -> VAD -> MFCC -> (CHI KHI CO TIENG) gui cua so sang luong suy luan
 *   [luong suy luan, uu tien thap] chay TFLM -> tra xac suat -> luong chinh cap nhat quyet dinh -> LED
 * Luong chinh co the bi chan toi ~0.7 s (ghi log qua USB, DSP...) ma I2S van khong tran bo dem.
 *
 * SUA SO VOI v1:
 *   - ++blocks chi tang khi duoc phep suy luan (v1 tang ca luc luong suy luan ban -> chay suy luan lien tuc ke ca im lang)
 *   - v3: suy luan DUNG 1 LAN o CUOI MOI CAU NOI (VAD theo so khoi, nen on thich nghi) thay vi theo chu ky co dinh.
 *         Ban v2 (chu ky + giu 1,2 s) lay cua so luc tieng moi bat dau (+0,26 s) va +1,6 s sau -> tu bi lech/cat -> kho nhan.
 *   - co ban/ruoi dung atomic; log gom 1 dong / 2 s (log nhieu qua USB CDC la nghi pham chan luong chinh)
 *   - them do 'loop gap' (khoang cach lon nhat giua 2 lan doc khoi), so lan khoi dong lai I2S, so khoi bi bo
 *
 * CHI BAO BANG LED:
 *   luc dau nhay RAT NHANH ~8 s .............. dang cho ban mo cong COM (xem log)
 *   3 nhay cham .............................. chuong trinh da chay, LED noi dung
 *   lap lai "2 nhay" ......................... LOI I2S/mic (audio_init/audio_start)
 *   lap lai "3 nhay" ......................... LOI mo hinh TFLM
 *   "4 nhay nhanh" + MA / "5 nhay nhanh" + MA .. loi doc I2S; MA = errno (nhay DAI = hang chuc, NGAN = hang don vi)
 *       (v2: MA 11 = 15 s khong co khoi am thanh nao; cac ma khac = I2S khong khoi dong lai duoc)
 *   1 lan sang dai (1 s) ..................... khoi dong xong
 *   15 s DAU: LED sang khi co tieng (kiem tra mic); sau do BAT_DEN -> sang, TAT_DEN -> tat */
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/drivers/uart.h>
#include "kws_log.h"

#include "audio.h"
#include "inference.h"
#include "kws_decision.h"
#include "kws_features.h"
#include "model_params.h"

/* Ham thong ke them trong audio_i2s_zephyr.c (co the chuyen vao audio.h). */
extern int audio_dropped_blocks(void);
extern int audio_restart_count(void);

LOG_MODULE_REGISTER(main, LOG_LEVEL_INF);

#define INFER_EVERY_BLOCKS 16       /* 16 x 16 ms = 256 ms giua hai yeu cau suy luan */

/* Chon 1 trong 2 bo thong so. Nguong ap cho TRUNG BINH cua cac ket qua suy luan lien tiep.
 * Diem khoi dau, PHAI chinh tren thiet bi that. */
#define KWS_FAST_INFER 0            /* 0 = suy luan cham (~1 s/lan); 1 = suy luan nhanh (< 300 ms/lan, sau khi bat CMSIS-NN/-O2) */
#if KWS_FAST_INFER
#define KWS_THR_BAT 0.70f
#define KWS_THR_TAT 0.65f
#define KWS_WINDOW  1
#define KWS_REFRACTORY 0 /* Endpoint: do not skip subsequent commands */
#else
#define KWS_THR_BAT 0.70f           /* v2: 0.85 da lam rot ca ket qua BAT=83% (dung) */
#define KWS_THR_TAT 0.55f           /* ha nguong de thu; tang lai neu bao nham (FAR) */
#define KWS_WINDOW  1
#define KWS_REFRACTORY 0 /* Endpoint: do not skip subsequent commands */
#endif

/* KIEU KICH HOAT SUY LUAN
 *   1 = THEO CUOI CAU (mac dinh): doi tieng noi ket thuc (im ~200 ms) roi suy luan DUNG 1 LAN tren 1 s cuoi.
 *       Tu 'bat den'/'tat den' nam gon trong cua so (giong luc train: cua so 1 s co tu o giua) va
 *       khong ton suy luan cho tieng on.
 *   0 = LIEN TUC: cu 256 ms yeu cau 1 lan (v1; cua so roi vao tu o vi tri ngau nhien). */
#define KWS_TRIGGER_ENDPOINT 1

/* VAD thich nghi, tinh theo SO KHOI (1 khoi = 16 ms, khong phu thuoc thoi gian that nen khong lech khi luong chinh bi chan).
 * 'Co tieng' khi RMS khoi 16 ms > VAD_MULT * nen_on + VAD_ADD. Nen on len cham (TAU_UP), xuong nhanh (TAU_DOWN), bi chan tren. */
#define VAD_MULT 4.0f
#define VAD_ADD 200
#define VAD_NOISE_INIT 150.0f
#define VAD_NOISE_MIN 40.0f
#define VAD_NOISE_MAX 300.0f
#define VAD_TAU_UP 256.0f
#define VAD_TAU_DOWN 16.0f
#define END_SILENCE_BLOCKS 13       /* ~208 ms im lang = het cau */
#define MIN_VOICED_BLOCKS 6         /* it nhat ~100 ms co tieng (loai tieng 'tach', cham do vat) */
#define MAX_UTT_BLOCKS 150          /* cau dai hon ~2,4 s khong phai lenh -> bo qua */

#define PRINT_LEVELS 1              /* log muc tin hieu / thoi gian xu ly */
#define PRINT_PERIOD_MS 2000        /* gom 1 dong / 2 s (it log hon -> it chan luong chinh hon) */
#define PRINT_RAW 0                 /* 1 = in them 8 mau tho moi chu ky (de debug DC/kenh) */
#define RUN_CPU_BENCH 1             /* do toc do CPU 1 lan luc khoi dong (~0,2 s) */
#define WAIT_TERMINAL_MS 8000       /* cho ban mo cong COM (USB CDC); 0 = khong cho */
#define MIC_CHECK_MS 15000          /* 15 s dau: LED phan anh co tieng hay khong (khong suy luan) */
#define MIC_LED_RMS  150            /* RMS cua khoi 16 ms de coi la 'co tieng' (int16) */
#define INFER_STACK_SIZE 6144
#define INFER_PRIORITY 5            /* so lon hon = uu tien THAP hon luong chinh (main = 0) */

static const struct gpio_dt_spec led = GPIO_DT_SPEC_GET(DT_ALIAS(kws_led), gpios);
static features_t g_feats;
static kws_state_t g_kws;

/* ---------------- phat hien cuoi cau (VAD) ---------------- */
/* BEGIN ENDPOINT */
struct vad {
    float noise;
    bool in_utt;
    bool lockout;                  /* sau khi noi qua dai: bo qua den khi im lang du lau */
    uint32_t tick, start, last_voice, voiced, quiet;
    uint32_t speech_start, speech_last;
};

static void vad_init(struct vad *v)
{
    memset(v, 0, sizeof(*v));
    v->noise = VAD_NOISE_INIT;
}

/* Goi moi khoi 16 ms voi RMS cua khoi. Tra ve true DUNG 1 LAN khi vua ket thuc mot cau hop le. */
static bool vad_update(struct vad *v, int brms)
{
    bool fire = false;
    v->tick++;
    bool voice = (float)brms > VAD_MULT * v->noise + (float)VAD_ADD;

    if (v->lockout) {                              /* cau qua dai: doi het tieng roi moi nhan cau moi */
        v->quiet = voice ? 0 : v->quiet + 1;
        if (v->quiet >= END_SILENCE_BLOCKS) {
            v->lockout = false;
        }
        return false;
    }
    if (voice) {
        if (!v->in_utt) {
            v->in_utt = true;
            v->start = v->tick;
            v->speech_start = k_cycle_get_32();
            v->voiced = 0;
        }
        v->last_voice = v->tick;
        v->speech_last = k_cycle_get_32();
        v->voiced++;
        if (v->tick - v->start > MAX_UTT_BLOCKS) {  /* noi qua dai: khong phai lenh */
            v->in_utt = false;
            v->lockout = true;
            v->quiet = 0;
        }
    } else if (!v->in_utt) {                       /* chi theo doi nen on khi khong trong cau */
        float tau = ((float)brms < v->noise) ? VAD_TAU_DOWN : VAD_TAU_UP;
        v->noise += ((float)brms - v->noise) / tau;
        if (v->noise < VAD_NOISE_MIN) {
            v->noise = VAD_NOISE_MIN;
        } else if (v->noise > VAD_NOISE_MAX) {
            v->noise = VAD_NOISE_MAX;
        }
    } else if (v->tick - v->last_voice >= END_SILENCE_BLOCKS) {
        v->in_utt = false;
        fire = (v->voiced >= MIN_VOICED_BLOCKS);
    }
    return fire;
}
/* END ENDPOINT */

/* ---------------- luong suy luan ---------------- */
struct latency_trace {
    uint32_t id, start, last, endpoint, mfcc_start, ready, infer_start, infer_end;
};
static struct latency_trace pending;
static uint32_t trace_id;
static uint32_t elapsed(uint32_t a, uint32_t b) {
    return k_cyc_to_us_floor32(b - a);
}
struct infer_result {
    struct latency_trace trace;
    float p[MODEL_N_CLASSES];
    uint32_t us;
};
K_THREAD_STACK_DEFINE(g_infer_stack, INFER_STACK_SIZE);
static struct k_thread g_infer_thread;
K_SEM_DEFINE(g_infer_req, 0, 1);
K_MSGQ_DEFINE(g_infer_q, sizeof(struct infer_result), 4, 4);
static int8_t g_infer_in[MODEL_N_FRAMES * MODEL_N_MFCC];
static atomic_t g_infer_busy = ATOMIC_INIT(0);

static void infer_entry(void *a, void *b, void *c)
{
    (void)a; (void)b; (void)c;
    while (1) {
        k_sem_take(&g_infer_req, K_FOREVER);
        struct infer_result r;
        r.trace = pending;
        uint32_t t0 = k_cycle_get_32();
        r.trace.infer_start = t0;
        int rc = inference_run(g_infer_in, r.p);
        r.trace.infer_end = k_cycle_get_32();
        r.us = elapsed(t0, r.trace.infer_end);   /* do phan giai ~30,5 us (dong ho RTC 32768 Hz tren nRF52) */
        atomic_set(&g_infer_busy, 0);
        if (rc == 0) {
            k_msgq_put(&g_infer_q, &r, K_NO_WAIT);
        }
    }
}

/* ---------------- tien ich LED ---------------- */
static void wait_for_terminal(void)
{
#if DT_HAS_CHOSEN(zephyr_console) && DT_NODE_HAS_COMPAT(DT_CHOSEN(zephyr_console), zephyr_cdc_acm_uart)
    const struct device *con = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));
    uint32_t dtr = 0;
    for (int t = 0; t < WAIT_TERMINAL_MS && !dtr; t += 100) {
        uart_line_ctrl_get(con, UART_LINE_CTRL_DTR, &dtr);
        gpio_pin_toggle_dt(&led);
        k_msleep(100);
    }
    gpio_pin_set_dt(&led, 0);
    k_msleep(300);
#endif
}

static void blink(int n, int on_ms, int off_ms)
{
    for (int i = 0; i < n; i++) {
        gpio_pin_set_dt(&led, 1);
        k_msleep(on_ms);
        gpio_pin_set_dt(&led, 0);
        k_msleep(off_ms);
    }
}

static void fail_forever(int n)
{
    while (1) {
        blink(n, 150, 250);
        k_msleep(1500);
    }
}

static void show_code(int code)
{
    if (code < 0) {
        code = -code;
    }
    for (int i = 0; i < (code / 10) % 10; i++) {   /* hang chuc: nhay DAI */
        gpio_pin_set_dt(&led, 1);
        k_msleep(1000);
        gpio_pin_set_dt(&led, 0);
        k_msleep(600);
    }
    k_msleep(800);
    for (int i = 0; i < code % 10; i++) {          /* hang don vi: nhay NGAN */
        gpio_pin_set_dt(&led, 1);
        k_msleep(250);
        gpio_pin_set_dt(&led, 0);
        k_msleep(500);
    }
}

static void fail_with_code(int marker, int code)
{
    while (1) {
        blink(marker, 150, 250);
        k_msleep(1500);
        show_code(code);
        k_msleep(4000);
    }
}

#if RUN_CPU_BENCH
/* Do toc do CPU: 1 trieu phep nhan cong so nguyen. Ky vong ~80-150 ms neu CPU 64 MHz va build -O2.
 * Neu ra hang giay thi build chua toi uu hoac CPU/flash cham bat thuong. */
static void cpu_benchmark(void)
{
    static int8_t a[256], b[256];
    for (int i = 0; i < 256; i++) {
        a[i] = (int8_t)(i * 7);
        b[i] = (int8_t)(i * 13);
    }
    volatile int32_t sink = 0;
    int32_t acc = 0;
    uint32_t t0 = k_cycle_get_32();
    for (int i = 0; i < 1000000; i++) {
        acc += a[i & 255] * b[(i * 3) & 255];
    }
    uint32_t us = k_cyc_to_us_floor32(k_cycle_get_32() - t0);
    sink = acc;
    (void)sink;
    LOG_INF("Benchmark 1 trieu MAC: %u us  (-O2, 64 MHz: ~80000-150000 us)", (unsigned)us);
}
#endif

/* ---------------- main ---------------- */
int main(void)
{
    if (!gpio_is_ready_dt(&led) || gpio_pin_configure_dt(&led, GPIO_OUTPUT_INACTIVE) < 0) {
        LOG_ERR("LED khong san sang");
        return -1;
    }
    wait_for_terminal();
    printk("\r\n=== KWS LED firmware ===\r\n");
    blink(3, 300, 300);

    if (audio_init() < 0) {
        LOG_ERR("audio_init that bai");
        fail_forever(2);
    }
    if (inference_init() < 0) {
        LOG_ERR("inference_init that bai");
        fail_forever(3);
    }
    features_init(&g_feats);
    kws_cfg_t cfg = { .thr_bat = KWS_THR_BAT, .thr_tat = KWS_THR_TAT,
                      .window = KWS_WINDOW, .refractory = KWS_REFRACTORY };
    kws_init(&g_kws, &cfg);

    k_thread_create(&g_infer_thread, g_infer_stack, K_THREAD_STACK_SIZEOF(g_infer_stack),
                    infer_entry, NULL, NULL, NULL, INFER_PRIORITY, 0, K_NO_WAIT);
    k_thread_name_set(&g_infer_thread, "infer");

    LOG_INF("San sang. Noi 'bat den' / 'tat den'.");
#if RUN_CPU_BENCH
    cpu_benchmark();
#endif
    blink(1, 1000, 500);
    if (audio_start() < 0) {                  /* bat I2S + luong thu am NGAY truoc vong doc */
        fail_forever(2);
    }

    int16_t block[AUDIO_BLOCK_SAMPLES];
    int blocks = 0, read_errors = 0, last_err = 0, loud_periods = 0;
    (void)blocks;                         /* chi dung o che do kich hoat lien tuc */
    int64_t level_t0 = k_uptime_get();
    int64_t mic_end = level_t0 + MIC_CHECK_MS;
    bool mic_phase = true;
    int64_t sumsq = 0;
    int32_t peak = 0;
    uint32_t nsamp = 0, dsp_max_us = 0, inf_max_us = 0, inf_count = 0, req_count = 0, mfcc_max_us = 0;
    int64_t last_read_ms = 0;
    uint32_t gap_max_ms = 0;
    struct vad vad;
    vad_init(&vad);
    uint32_t utt_count = 0, busy_skip = 0;

    while (1) {
        int rc = audio_read_block(block);
        if (rc < 0) {
            last_err = rc;
            if (++read_errors == 1 || read_errors >= 31) {
                LOG_ERR("Audio read error: rc=%d restart=%d dropped=%d",
                        last_err, audio_restart_count(), audio_dropped_blocks());
            }
            if (read_errors >= 31) {
                read_errors = 0;
                features_init(&g_feats);
                vad_init(&vad);
                blocks = 0;
                last_read_ms = 0;
                k_msleep(100);
            }
            k_msleep(10);
            continue;
        }
        read_errors = 0;

        int64_t now = k_uptime_get();
        if (last_read_ms != 0) {
            uint32_t gap = (uint32_t)(now - last_read_ms);
            if (gap > gap_max_ms) {
                gap_max_ms = gap;               /* luong chinh bi chan bao lau giua 2 lan doc */
            }
        }
        last_read_ms = now;

        int64_t bsq = 0;
        for (int i = 0; i < AUDIO_BLOCK_SAMPLES; i++) {
            int32_t v = block[i];
            bsq += (int64_t)v * v;
            if (abs(v) > peak) peak = abs(v);
        }
        sumsq += bsq;
        nsamp += AUDIO_BLOCK_SAMPLES;
        int brms = (int)sqrtf((float)(bsq / AUDIO_BLOCK_SAMPLES));

        bool utt_end = vad_update(&vad, brms);
        uint32_t endpoint_cycle = k_cycle_get_32();
        if (utt_end) {
            utt_count++;
        }

        if (mic_phase) {                      /* kiem tra mic: LED theo muc am thanh */
            gpio_pin_set_dt(&led, brms > MIC_LED_RMS);
            if (now > mic_end) {
                mic_phase = false;
                gpio_pin_set_dt(&led, 0);
                LOG_INF("Het pha kiem tra mic. Bat dau nhan lenh.");
            }
        }
#if PRINT_LEVELS
        if (now - level_t0 >= PRINT_PERIOD_MS) {
            int rl, rr, ul;
            audio_channel_info(&rl, &rr, &ul);
            int rms_all = (int)sqrtf((float)(sumsq / (int64_t)nsamp));
            LOG_INF("mic: rms=%d peak=%d | trai=%d phai=%d dung=%s | DSP max=%u us (<16000) | suy luan max=%u us (%u/%u lan) | "
                    "MFCC max=%u ms | loop gap max=%u ms | nen=%d cau=%u ban=%u | i2s restart=%d bo=%d",
                    rms_all, (int)peak, rl, rr, ul ? "TRAI" : "PHAI",
                    (unsigned)dsp_max_us, (unsigned)inf_max_us, (unsigned)inf_count, (unsigned)req_count,
                    (unsigned)mfcc_max_us / 1000u, (unsigned)gap_max_ms, (int)vad.noise, (unsigned)utt_count, (unsigned)busy_skip,
                    audio_restart_count(), audio_dropped_blocks());
#if PRINT_RAW
            LOG_INF("raw: %d %d %d %d %d %d %d %d", block[0], block[1], block[2], block[3],
                    block[4], block[5], block[6], block[7]);
#endif
            if (peak >= 32000) {
                LOG_WRN("Am thanh bi bao hoa (peak=%d): noi xa mic hon (20-30 cm), giong binh thuong", (int)peak);
            }
            if (rms_all > 10000 && ++loud_periods == 2) {
                LOG_WRN("DU LIEU GIONG NHIEU NGAU NHIEN: kiem tra VDD mic -> 3V3, GND, chan SCK/WS/SD, L/R -> GND");
            }
            if (rms_all <= 10000) {
                loud_periods = 0;
            }
            sumsq = 0; peak = 0; nsamp = 0; dsp_max_us = 0; inf_max_us = 0; inf_count = 0; req_count = 0;
            mfcc_max_us = 0; utt_count = 0; busy_skip = 0;
            gap_max_ms = 0;
            level_t0 = now;
        }
#endif
        uint32_t d0 = k_cycle_get_32();
        features_push(&g_feats, block, AUDIO_BLOCK_SAMPLES);
        uint32_t d_us = k_cyc_to_us_floor32(k_cycle_get_32() - d0);
        if (d_us > dsp_max_us) {
            dsp_max_us = d_us;
        }

        /* yeu cau suy luan. Luu y: features_make_input tinh MFCC cho CA cua so ngay trong luong chinh (~0,3 s):
         * hang doi thu am (0,77 s) hap thu duoc, nhung can chuyen MFCC sang tinh tung khung trong features_push. */
        bool want = false;
#if KWS_TRIGGER_ENDPOINT
        want = utt_end && !mic_phase;
#else
        if (!mic_phase && features_ready(&g_feats) && !atomic_get(&g_infer_busy) && ++blocks >= INFER_EVERY_BLOCKS) {
            blocks = 0;
            want = true;
        }
#endif
        if (want && features_ready(&g_feats)) {
            if (atomic_get(&g_infer_busy)) {
                busy_skip++;
                LOG_WRN("LAT skipped: inference busy");                       /* luong suy luan con ban: bo cau nay */
            } else {
                pending = (struct latency_trace){ .id = ++trace_id, .start = vad.speech_start,
                    .last = vad.speech_last, .endpoint = endpoint_cycle };
                uint32_t m0 = k_cycle_get_32();
                pending.mfcc_start = m0;
                features_make_input(&g_feats, g_infer_in);
                pending.ready = k_cycle_get_32();
                uint32_t m_us = elapsed(m0, pending.ready);
                if (m_us > mfcc_max_us) {
                    mfcc_max_us = m_us;
                }
                atomic_set(&g_infer_busy, 1);
                req_count++;
                k_sem_give(&g_infer_req);
            }
        }

        /* nhan ket qua suy luan (khong chan) */
        struct infer_result res;
        while (k_msgq_get(&g_infer_q, &res, K_NO_WAIT) == 0) {
            inf_count++;
            if (res.us > inf_max_us) {
                inf_max_us = res.us;
            }
            uint32_t decision_start = k_cycle_get_32();
            kws_event_t ev = kws_update(&g_kws, res.p);
            int gpio_rc = 0;
            const char *label = "REJECT";
            if (!mic_phase && ev == KWS_BAT) {
                gpio_rc = gpio_pin_set_dt(&led, 1);
                label = "BAT_DEN";
            } else if (!mic_phase && ev == KWS_TAT) {
                gpio_rc = gpio_pin_set_dt(&led, 0);
                label = "TAT_DEN";
            }
            uint32_t done = k_cycle_get_32();
            struct latency_trace *t = &res.trace;
            LOG_INF("p(%%): BAT=%d TAT=%d unk=%d noise=%d (%u us)",
                (int)(res.p[0]*100), (int)(res.p[1]*100),
                (int)(res.p[2]*100), (int)(res.p[3]*100), (unsigned)res.us);
            if (!mic_phase) {
                LOG_INF("LAT id=%u cmd=%s gpio_rc=%d unit=us", t->id, label, gpio_rc);
                LOG_INF("LAT speech=%u vad=%u prep=%u mfcc=%u wait=%u infer=%u result_wait=%u decision_gpio=%u",
                    elapsed(t->start,t->last), elapsed(t->last,t->endpoint),
                    elapsed(t->endpoint,t->mfcc_start), elapsed(t->mfcc_start,t->ready),
                    elapsed(t->ready,t->infer_start), res.us,
                    elapsed(t->infer_end,decision_start), elapsed(decision_start,done));
                LOG_INF("LAT total=%u after_speech=%u", elapsed(t->start,done), elapsed(t->last,done));
            }
        }
    }
    return 0;
}