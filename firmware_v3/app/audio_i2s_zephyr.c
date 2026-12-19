/* Doc mic I2S (INMP441) bang Zephyr I2S API, tra ve mono int16 @ 16 kHz. CHUA CHAY tren phan cung o day.
 *
 * INMP441 lay mau o SCK/64. nRF I2S 16 bit x 2 kenh chi cho 32 xung SCK moi khung, nen:
 *   - cho nRF chay khung ~32 kHz (SCK ~1.024 MHz): mic lay mau ~16 kHz va moi mau xuat hien 2 lan lien tiep
 *   - audio_process.c chon kenh + chon pha roi giam 2:1 de lay lai luong 16 kHz that
 * (Dau hieu luc chua sua: cac mau lap thanh cap giong het nhau, vd "-75 -75 -52 -52".)
 *
 * v2 - KIEN TRUC MOI (de het "No room in RX queue"):
 *   [luong thu am, uu tien CAO]  i2s_read -> audio_proc_block -> hang doi g_audio_q (48 khoi = ~0.77 s)
 *   [luong chinh]                audio_read_block() chi lay tu hang doi
 *   Nho vay luong chinh bi chan (ghi log qua USB, DSP, ...) toi ~0.7 s van KHONG lam tran bo dem I2S.
 *   Khi I2S loi/ khoi dong lai, ~190 ms dau (mic on dinh lai) bi thay bang im lang, khong cho xung rac di tiep.
 * API (audio.h) khong doi. Them 2 ham thong ke: audio_dropped_blocks(), audio_restart_count(). */
#include <string.h>
#include <errno.h>
#include <zephyr/kernel.h>
#include <zephyr/device.h>
#include <zephyr/drivers/i2s.h>
#include "kws_log.h"
#include "audio.h"
#include "audio_process.h"

LOG_MODULE_REGISTER(audio, LOG_LEVEL_INF);

/* Zephyr moi doi MASTER/SLAVE thanh CONTROLLER/TARGET; giu tuong thich ban cu. */
#ifdef I2S_OPT_BIT_CLK_CONTROLLER
#define KWS_I2S_OPTS (I2S_OPT_BIT_CLK_CONTROLLER | I2S_OPT_FRAME_CLK_CONTROLLER)
#else
#define KWS_I2S_OPTS (I2S_OPT_BIT_CLK_MASTER | I2S_OPT_FRAME_CLK_MASTER)
#endif

_Static_assert(AUDIO_BLOCK_SAMPLES == AUDIO_PROC_OUT_SAMPLES, "AUDIO_BLOCK_SAMPLES phai bang AUDIO_PROC_OUT_SAMPLES");

#define AUDIO_CHANNELS      2
#define AUDIO_USE_LEFT      1       /* mac dinh; audio_process tu chon lai kenh yen hon sau ~3 s */
#define BLOCK_BYTES         (AUDIO_PROC_FRAMES * AUDIO_CHANNELS * 2)   /* 16 bit: 2048 byte = 16 ms */
#define SLAB_BLOCKS         24      /* phai >= CONFIG_I2S_NRFX_RX_BLOCK_COUNT (prj.conf) + 2 ; 24 x 2 KB = 48 KB */

#define AUDIO_Q_BLOCKS      48      /* hang doi sau xu ly: 48 x 512 byte = 24 KB = ~0.77 s dem cho luong chinh */
#define AUDIO_SKIP_BLOCKS   12      /* bo ~190 ms sau khi start/ khoi dong lai I2S (mic INMP441 can ~85 ms on dinh) */
#define CAP_STACK_SIZE      3072
#define CAP_PRIORITY        K_PRIO_COOP(7)   /* cao hon moi luong thuong (main, suy luan, log) */
#define READ_TIMEOUT_MS     500

static const struct device *const i2s_dev = DEVICE_DT_GET(DT_NODELABEL(i2s0));
K_MEM_SLAB_DEFINE_STATIC(rx_slab, BLOCK_BYTES, SLAB_BLOCKS, 4);
K_MSGQ_DEFINE(g_audio_q, AUDIO_BLOCK_SAMPLES * sizeof(int16_t), AUDIO_Q_BLOCKS, 4);
K_THREAD_STACK_DEFINE(s_cap_stack, CAP_STACK_SIZE);
static struct k_thread s_cap_thread;

static struct i2s_config s_cfg;
static audio_proc_t s_proc;
static bool s_logged;
static bool s_started;
static volatile int s_skip;                 /* so khoi con phai bo (chi luong thu am dung, tru luc audio_start) */
static volatile int s_fatal;                /* < 0: khong khoi dong lai noi I2S -> audio_read_block tra loi nay */
static atomic_t s_dropped;                  /* so khoi bi bo vi hang doi day (luong chinh qua cham) */
static atomic_t s_restarts;                 /* so lan khoi dong lai I2S */
static int16_t s_out[AUDIO_BLOCK_SAMPLES];
static int16_t s_drop_tmp[AUDIO_BLOCK_SAMPLES];

int audio_init(void)
{
    if (!device_is_ready(i2s_dev)) {
        LOG_ERR("I2S chua san sang (kiem tra overlay/chan)");
        return -ENODEV;
    }
    audio_proc_init(&s_proc, AUDIO_USE_LEFT);

    struct i2s_config cfg = {
        .word_size = 16,
        .channels = AUDIO_CHANNELS,
        .format = I2S_FMT_DATA_FORMAT_I2S,
        .options = KWS_I2S_OPTS,
        .frame_clk_freq = 32000,
        .mem_slab = &rx_slab,
        .block_size = BLOCK_BYTES,
        .timeout = 300,
    };
    /* nRF52 I2S chi tao duoc tan so roi rac tu PCLK32M: thu cac tan so khung gan 32 kHz (mic = mot nua). */
    static const uint32_t rates[] = { 32000, 32258, 31250 };
    int ret = -EINVAL;
    for (size_t i = 0; i < ARRAY_SIZE(rates); i++) {
        cfg.frame_clk_freq = rates[i];
        ret = i2s_configure(i2s_dev, I2S_DIR_RX, &cfg);
        if (ret == 0) {
            LOG_INF("I2S dung tan so khung %u Hz (mic lay mau %u Hz)", (unsigned)rates[i], (unsigned)(rates[i] / 2));
            break;
        }
        LOG_WRN("i2s_configure %u Hz loi: %d", (unsigned)rates[i], ret);
    }
    if (ret < 0) {
        LOG_ERR("Khong cau hinh duoc I2S o tan so nao");
        return ret;
    }
    s_cfg = cfg;
    return 0;
}

/* Khi driver o trang thai LOI (tran bo dem): bo het, cau hinh lai, chay lai. */
static int audio_restart(void)
{
    i2s_trigger(i2s_dev, I2S_DIR_RX, I2S_TRIGGER_DROP);
    int r = i2s_configure(i2s_dev, I2S_DIR_RX, &s_cfg);
    if (r < 0) {
        return r;
    }
    return i2s_trigger(i2s_dev, I2S_DIR_RX, I2S_TRIGGER_START);
}

/* Dua khoi vao hang doi; neu day thi bo khoi CU NHAT de giu am thanh moi nhat. */
static void push_block(const int16_t *blk)
{
    if (k_msgq_put(&g_audio_q, blk, K_NO_WAIT) != 0) {
        (void)k_msgq_get(&g_audio_q, s_drop_tmp, K_NO_WAIT);
        (void)k_msgq_put(&g_audio_q, blk, K_NO_WAIT);
        atomic_inc(&s_dropped);
    }
}

static void capture_entry(void *a, void *b, void *c)
{
    (void)a; (void)b; (void)c;
    int restart_fails = 0;
    int timeouts_logged = 0;
    int consecutive_errors = 0;

    while (1) {
        void *mem;
        size_t size;
        int ret = i2s_read(i2s_dev, &mem, &size);
        if (ret < 0) {
            if (++consecutive_errors >= 3 || ret == -EIO) {
                consecutive_errors = 0;                          /* driver o trang thai loi: thuong la tran bo dem */
                int r = audio_restart();
                atomic_inc(&s_restarts);
                s_skip = AUDIO_SKIP_BLOCKS;
                if (atomic_get(&s_restarts) <= 10) {
                    LOG_WRN("Khoi dong lai I2S: %d", r);
                }
                if (r < 0) {
                    if (++restart_fails >= 20) {
                        s_fatal = r;
                    }
                    k_msleep(100);
                } else {
                    restart_fails = 0;
                    s_fatal = 0;
                    audio_proc_init(&s_proc, AUDIO_USE_LEFT);
                    s_logged = false;
                    k_msgq_purge(&g_audio_q);
                }
            } else if (timeouts_logged++ < 5) {
                LOG_ERR("i2s_read loi: %d (-11 = het gio, khong co du lieu)", ret);
            }
            k_msleep(10);
            continue;
        }
        consecutive_errors = 0;
        restart_fails = 0;
        s_fatal = 0;

        if (size != BLOCK_BYTES) {                      /* khong bao gio xay ra voi cau hinh nay; chong lech */
            k_mem_slab_free(&rx_slab, mem);
            continue;
        }
        if (s_skip > 0) {                               /* mic dang on dinh lai: thay bang im lang, giu dung nhip 16 ms */
            s_skip--;
            k_mem_slab_free(&rx_slab, mem);
            memset(s_out, 0, sizeof(s_out));
            push_block(s_out);
            continue;
        }
        audio_proc_block(&s_proc, (const int16_t *)mem, s_out);
        k_mem_slab_free(&rx_slab, mem);      /* Zephyr cu (< 3.7): k_mem_slab_free(&rx_slab, &mem) */
        push_block(s_out);

        if (s_proc.decided && !s_logged) {
            s_logged = true;
            LOG_INF("Chon kenh: %s, pha giam mau %d (RMS trai=%d phai=%d). Neu CA HAI > 10000 thi mic khong co du lieu that",
                    s_proc.use_left ? "TRAI" : "PHAI", s_proc.phase, s_proc.rms_l, s_proc.rms_r);
        }
    }
}

int audio_start(void)
{
    if (s_started) {
        return 0;
    }
    s_skip = AUDIO_SKIP_BLOCKS;
    int ret = i2s_trigger(i2s_dev, I2S_DIR_RX, I2S_TRIGGER_START);
    if (ret < 0) {
        LOG_ERR("i2s_trigger loi: %d", ret);
        return ret;
    }
    k_thread_create(&s_cap_thread, s_cap_stack, K_THREAD_STACK_SIZEOF(s_cap_stack),
                    capture_entry, NULL, NULL, NULL, CAP_PRIORITY, 0, K_NO_WAIT);
    k_thread_name_set(&s_cap_thread, "audio_cap");
    s_started = true;
    return 0;
}

/* Lay mot khoi 16 ms (AUDIO_BLOCK_SAMPLES mau int16). 0 = ok; <0 = khong co du lieu trong 500 ms (-EAGAIN)
 * hoac I2S khong khoi dong lai duoc (ma loi that). Main dem loi lien tiep (>30 -> bao loi bang LED). */
int audio_read_block(int16_t *dst)
{
    int fatal = s_fatal;
    if (fatal < 0) {
        return fatal;
    }
    if (k_msgq_get(&g_audio_q, dst, K_MSEC(READ_TIMEOUT_MS)) != 0) {
        return -EAGAIN;
    }
    return 0;
}

void audio_channel_info(int *rms_l, int *rms_r, int *use_left)
{
    *rms_l = s_proc.rms_l;
    *rms_r = s_proc.rms_r;
    *use_left = s_proc.use_left;
}

int audio_dropped_blocks(void)
{
    return (int)atomic_get(&s_dropped);
}

int audio_restart_count(void)
{
    return (int)atomic_get(&s_restarts);
}
