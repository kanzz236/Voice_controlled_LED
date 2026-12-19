#pragma once
/* Log qua printk (cung duong in ra voi chuong trinh thu TFLM cu), thay cho he thong logging cua Zephyr.
 * Chi dung %d/%u/%s (printk mac dinh khong ho tro %f). */
#include <zephyr/sys/printk.h>

#define LOG_MODULE_REGISTER(name, level)
#define LOG_INF(fmt, ...) printk("[INF] " fmt "\r\n", ##__VA_ARGS__)
#define LOG_WRN(fmt, ...) printk("[WRN] " fmt "\r\n", ##__VA_ARGS__)
#define LOG_ERR(fmt, ...) printk("[ERR] " fmt "\r\n", ##__VA_ARGS__)
