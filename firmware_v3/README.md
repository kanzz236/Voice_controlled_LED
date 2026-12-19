# Firmware v3 – Offline Voice-Controlled LED on nRF52840

## 1. Tổng quan

Firmware v3 triển khai model **Training V3 x10 – DS-CNN v0.1 INT8** trực tiếp trên vi điều khiển nRF52840, nhận dạng hai câu lệnh tiếng Việt “Bật đèn” và “Tắt đèn” mà không cần kết nối Internet.

Bản cập nhật tối ưu (v3.1, được giữ tên thư mục `firmware_v3`) sử dụng Zephyr RTOS, CMSIS-DSP và CMSIS-NN để giảm thời gian xử lý MFCC và suy luận.

**Cấu hình:**

| Thành phần | Thông số |
|---|---|
| MCU | nRF52840 – ARM Cortex-M4F, 64 MHz |
| Flash / RAM | 1 MiB / 256 KiB |
| Microphone | INMP441 (MEMS kỹ thuật số, I2S) |
| SDK | nRF Connect SDK v3.4.1 |
| RTOS | Zephyr |
| Inference Engine | TensorFlow Lite Micro |
| Model | DS-CNN v0.1, INT8, 32,34 KiB |
| Input / Output | 1 × 63 × 13 × 1 / 1 × 4 |
| Audio sau tiền xử lý | PCM mono int16, 16 kHz danh định |
| Điều khiển | LED qua GPIO, active-high |

## 2. Kết nối phần cứng

Các chân dưới đây được khai báo trong `app.overlay`. Đối chiếu tên chân trên board Pro Micro nRF52840 với số GPIO của SoC.

| INMP441 | nRF52840 | Chức năng |
|---|---|---|
| VDD | 3V3 | Nguồn microphone |
| GND | GND | Mass chung |
| SCK | P0.17 | Bit clock I2S |
| WS | P0.20 | Word select |
| SD | P0.22 | Dữ liệu âm thanh |
| L/R | GND | Chọn kênh trái |

Kết nối LED:

```text
P0.24 → Điện trở 220 Ω → LED → GND
```

Không cấp 5 V trực tiếp vào VDD của microphone hoặc chân GPIO. Board được cấp qua USB khi lập trình; khi đo từ nguồn ngoài, chỉ cấp 5 V vào RAW nếu board hỗ trợ điện áp đó và ngắt USB để tránh cấp nguồn song song.

## 3. Kiến trúc firmware

### Pipeline xử lý

```text
INMP441 (I2S)
        ↓
Thu nhận PCM theo block
        ↓
Chọn kênh, giảm mẫu 2:1, lọc DC
        ↓
Audio Message Queue / Ring Buffer
        ↓
VAD Endpoint Detection
        ↓
MFCC (63 × 13)
        ↓
CMN + Z-score
        ↓
Lượng tử hóa INT8
        ↓
TensorFlow Lite Micro (DS-CNN)
        ↓
BAT_DEN / TAT_DEN / unknown / Noise
        ↓
Quyết định theo xác suất
        ↓
Điều khiển GPIO LED
```

### Kiến trúc đa luồng

Firmware tổ chức ba luồng trên một lõi CPU:

| Thread | Chức năng |
|---|---|
| Audio Capture Thread | Thu âm liên tục, xử lý block PCM và đưa vào message queue |
| Main Thread | Điều phối VAD, trích xuất MFCC, nhận kết quả và điều khiển GPIO |
| Inference Thread | Chờ semaphore, thực thi model TFLM và trả kết quả |

Mỗi block PCM có 256 mẫu, tương ứng khoảng 16 ms.

- Audio Message Queue: 48 block.
- I2S RX Queue: 16 block.
- Memory Slab: 24 block.
- Ring Buffer: 16.000 mẫu int16.

Kiến trúc đa luồng giúp hạn chế việc suy luận AI làm gián đoạn quá trình thu âm, giảm nguy cơ tràn bộ đệm I2S. Tuy nhiên, bộ đệm vẫn có thể bị đầy nếu hệ thống quá tải kéo dài.

### Tiền xử lý tín hiệu

Firmware cấu hình I2S stereo 16 bit với tần số khung gần 32 kHz, sau đó thực hiện:

- Lựa chọn kênh microphone.
- Giảm mẫu 2:1 để khắc phục hiện tượng mẫu lặp đã quan sát.
- Chuyển dữ liệu về PCM mono int16, gần 16 kHz.
- Lọc thành phần DC.

Giảm mẫu 2:1 là giải pháp thực nghiệm của phần cứng hiện tại, không phải cấu hình chuẩn cho mọi INMP441. Tần số lấy mẫu vật lý cần được xác minh bằng thiết bị đo.

### VAD – Voice Activity Detection

VAD sử dụng ngưỡng RMS thích nghi theo mức nhiễu nền để xác định hoạt động tiếng nói.

| Thông số | Giá trị |
|---|---:|
| Block duration | 16 ms |
| Minimum voiced blocks | 6 |
| Endpoint silence blocks | 13 |
| Endpoint waiting time | Khoảng 208 ms |
| Maximum utterance duration | 2,4 s |

Model chỉ được kích hoạt khi phát hiện đoạn tiếng nói phù hợp đã kết thúc, giúp giảm số lần suy luận không cần thiết.

### Quyết định câu lệnh

| Lớp | Ngưỡng với `KWS_FAST_INFER=0` | Hành động |
|---|---:|---|
| BAT_DEN | 70% | Bật LED |
| TAT_DEN | 55% | Tắt LED |
| unknown | – | Giữ nguyên LED |
| Noise | – | Giữ nguyên LED |

Khi `KWS_FAST_INFER=1`, ngưỡng TAT_DEN là 65%, BAT_DEN vẫn là 70%.

Cấu hình lưu trong source đang là `KWS_FAST_INFER=0`. Cần kiểm tra macro trong bản build thực tế.

## 4. Cấu trúc mã nguồn

```text
firmware_v3/
├── app/
│   ├── main.c
│   ├── audio.h
│   ├── audio_i2s_zephyr.c
│   ├── audio_process.c
│   ├── audio_process.h
│   ├── inference.cc
│   ├── inference.h
│   ├── kws_decision.c
│   ├── kws_decision.h
│   ├── kws_log.h
│   └── main_smoke_test.c
├── dsp/
│   ├── fft.h
│   ├── fft_portable.c
│   ├── fft_cmsis.c
│   ├── mfcc.c
│   ├── mfcc.h
│   ├── kws_features.c
│   └── kws_features.h
├── export/
│   ├── model.tflite
│   ├── kws_model_data.h
│   ├── model_params.h
│   ├── mfcc_tables.h
│   ├── test_vector.h
│   └── chain_expected.h
├── CMakeLists.txt
├── prj.conf
├── cmsis_nn.conf
├── app.overlay
└── README.md
```

### Nhóm APP

| File | Chức năng |
|---|---|
| `main.c` | Điều phối đa luồng, VAD, quyết định LED và đo latency |
| `audio_i2s_zephyr.c` | Driver I2S, bộ đệm và luồng thu âm |
| `audio_process.c` | Chọn kênh, giảm mẫu 2:1 và lọc DC |
| `inference.cc` | Khởi tạo TFLM, Tensor Arena và thực thi model |
| `kws_decision.c` | Kiểm tra xác suất và quyết định câu lệnh |
| `main_smoke_test.c` | Kiểm thử chuỗi DSP và model bằng vector tham chiếu |

### Nhóm DSP

| File | Chức năng |
|---|---|
| `fft_portable.c` | FFT bằng ngôn ngữ C thuần |
| `fft_cmsis.c` | FFT tối ưu bằng CMSIS-DSP |
| `mfcc.c` | Tính phổ công suất, Mel filterbank, Log-Mel và DCT |
| `kws_features.c` | Quản lý buffer, MFCC, CMN, Z-score và lượng tử hóa đặc trưng |

### Nhóm EXPORT

| File | Chức năng |
|---|---|
| `model.tflite` | Model TensorFlow Lite INT8 |
| `kws_model_data.h` | Model dưới dạng mảng byte C |
| `model_params.h` | Mean/std, scale, zero point và thứ tự lớp |
| `mfcc_tables.h` | Các bảng hệ số Hann, Mel và DCT tính trước |
| `test_vector.h` | Dữ liệu âm thanh kiểm thử |
| `chain_expected.h` | Kết quả tham chiếu cho smoke test |

Các file trong `export/` được sinh bởi pipeline training. Khi thay đổi model, cần cập nhật đồng bộ để tránh sai lệch tham số chuẩn hóa, lượng tử hóa và MFCC.

## 5. Hướng dẫn build và nạp firmware

### Chuẩn bị môi trường

- nRF Connect SDK v3.4.1.
- nRF Connect SDK Toolchain v3.4.1.
- nRF Connect for VS Code.
- TensorFlow Lite Micro.
- CMSIS-DSP.
- CMSIS-NN.

Chạy từ thư mục `firmware_v3/`:

```powershell
cd D:\nRF52840_his\firmware_v3
west boards | Select-String "promicro"
```

Nên sử dụng đường dẫn không có khoảng trắng để tránh lỗi công cụ build. Nếu SDK hiển thị tên board khác, thay `promicro_nrf52840` bằng đúng board target đang sử dụng.

### Smoke test

Kiểm thử mô hình và DSP mà không cần microphone:

```powershell
west build -p always -b promicro_nrf52840 -d build_smoke . -- -DKWS_SMOKE_TEST=ON -DKWS_USE_CMSIS_DSP=ON
```

Smoke test gồm hai phần:

- **Test A – DSP:** So sánh tensor INT8 được tạo bởi firmware với vector tham chiếu.
- **Test B – Model:** So sánh đầu ra TFLM với kết quả TensorFlow Lite trên máy tính trong dung sai cho phép.

Nạp artifact trong `build_smoke/` hoặc sử dụng lệnh sau nếu programmer hỗ trợ:

```powershell
west flash -d build_smoke
```

Chỉ tiếp tục bản nhận dạng thực khi các kiểm thử đạt PASS.

### Build firmware chính thức

```powershell
west build -p always -b promicro_nrf52840 -d build . -- -DKWS_SMOKE_TEST=OFF -DKWS_USE_CMSIS_DSP=ON -DEXTRA_CONF_FILE=cmsis_nn.conf
```

Các cấu hình tối ưu chính:

```ini
CONFIG_SPEED_OPTIMIZATIONS=y
CONFIG_CMSIS_DSP=y
CONFIG_CMSIS_DSP_TRANSFORM=y
CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y
```

Tên Kconfig có thể thay đổi theo phiên bản SDK. Nếu symbol không tồn tại, cần kiểm tra cấu hình của đúng SDK đang sử dụng.

### Nạp firmware

Nếu sử dụng programmer/debug runner được hỗ trợ:

```powershell
west flash -d build
```

Nếu sử dụng bootloader USB/UF2, chuyển board vào chế độ bootloader và nạp file UF2 tương ứng nếu build có sinh.

Kiểm tra file đầu ra:

```powershell
Get-ChildItem .\build -Recurse -Include zephyr.uf2,zephyr.hex
```

Không đổi đuôi file HEX thành UF2. Phương pháp nạp phụ thuộc bootloader hoặc programmer của board.

### Kiểm tra cấu hình CMSIS-NN

```powershell
Get-ChildItem .\build -Recurse -Force -Filter .config |
  Select-String -Pattern 'CMSIS_NN|CMSIS_DSP|SPEED_OPTIMIZATIONS'
```

Kiểm tra các kernel tối ưu được liên kết:

```powershell
Get-ChildItem .\build -Recurse -Filter zephyr.map |
  Select-String -Pattern 'arm_convolve_s8|arm_convolve_wrapper_s8|arm_depthwise_conv|arm_fully_connected_s8'
```

Không kết luận CMSIS-NN đã hoạt động chỉ dựa trên nội dung `prj.conf`.

### Chạy và kiểm thử

Mở cổng serial/USB CDC tương ứng bằng PuTTY (máy thực nghiệm sử dụng COM9).

Chờ hoàn thành giai đoạn kiểm tra microphone ban đầu khoảng 15 giây, sau đó phát âm lần lượt:

- “Bật đèn”.
- “Tắt đèn”.

Các thông số được theo dõi qua log:

- Xác suất dự đoán của bốn lớp.
- RMS và peak của tín hiệu âm thanh.
- Thời gian xử lý MFCC.
- Thời gian suy luận.
- Độ trễ phản hồi tổng.
- Số lần khởi động lại I2S.
- Số block âm thanh bị bỏ.

## 6. Kết quả thực nghiệm

### Tối ưu thời gian xử lý

| Firmware | MFCC (ms) | Inference (ms) | Sau tiếng nói (ms) |
|---|---:|---:|---:|
| Ban đầu | ~335 | ~1.247 | ~1.790 |
| CMSIS-DSP | ~149,9 | ~1.253 | ~1.619 |
| **CMSIS-DSP + CMSIS-NN** | **148,75** | **63,13** | **428,63** |

Sau tối ưu:

- MFCC nhanh hơn khoảng 2,25 lần.
- Inference nhanh hơn khoảng 19,8 lần.
- Thời gian suy luận giảm khoảng 94,9%.
- Độ trễ nội bộ sau tiếng nói giảm khoảng 76%.

### Độ trễ phản hồi

Kết quả đo tự động từ log COM9 ngày 19/12/2026:

| Giai đoạn | Trung bình (ms) |
|---|---:|
| Thời lượng tiếng nói theo VAD | 327,23 |
| Chờ VAD endpoint | 206,33 |
| MFCC + chuẩn hóa + INT8 | 148,75 |
| Inference | 63,13 |
| **Tổng từ VAD bắt đầu đến quyết định/GPIO** | **755,87** |
| **Sau mốc tiếng nói cuối theo VAD** | **428,63** |

| Metric | Result |
|---|---:|
| Average latency | 755,87 ms |
| Minimum latency | 634,98 ms |
| Maximum latency | 841,28 ms |
| Standard deviation | 47,53 ms |
| After-speech latency | 428,63 ms |

Độ trễ được thống kê trên 34 sự kiện được chấp nhận.

| Kết quả nhận dạng trong log | Số sự kiện |
|---|---:|
| BAT_DEN | 17 |
| TAT_DEN | 17 |
| REJECT | 2 |
| Total | 36 |

Cả 34 lệnh được chấp nhận đều có `gpio_rc=0`. Chưa có nhãn lệnh dự định đầy đủ để tính độ chính xác nhận dạng trên phần cứng từ log này.

LAT sử dụng đơn vị micro giây, chia 1.000 để chuyển sang mili giây. Đây là độ trễ nội bộ theo các mốc VAD và GPIO, không phải phép đo đồng bộ thời điểm sóng âm tới microphone và thời điểm LED phát sáng vật lý.

### Tài nguyên phần cứng

| Thông số | Giá trị |
|---|---:|
| Flash vật lý | 1 MiB |
| RAM vật lý | 256 KiB |
| Model INT8 | 32,34 KiB |
| Tensor Arena cấp phát | 24 KiB |
| Ring Buffer âm thanh | 31,25 KiB |
| I2S restart (phiên log cuối) | 0 |
| Block âm thanh bị bỏ (phiên log cuối) | 0 |

Tensor Arena bản trước sử dụng 18.036 byte. Chưa xác nhận mức sử dụng thực tế của build tối ưu cuối.

Các số liệu trên không đại diện cho tổng dung lượng Flash và RAM sử dụng của firmware.

### Tiêu thụ điện năng

Đo dòng DC tại đầu vào RAW của board, sử dụng nguồn 5 V danh định và đồng hồ vạn năng.

Cả hai trạng thái đều duy trì thu âm và VAD, không phát lệnh trong khoảng đo 30 giây.

| Trạng thái | Dòng điện (mA) | Công suất (mW) | Năng lượng trong 30 s (mJ) |
|---|---:|---:|---:|
| LED tắt | 3,0 | 15,0 | 450 |
| LED sáng | 6,7 | 33,5 | 1.005 |
| Chênh lệch | 3,7 | 18,5 | 555 |

Công thức:

```text
P = U × I
E = P × t
```

Dòng điện qua LED được ước tính từ điện áp trên điện trở:

```text
R = 220 Ω
V_R = 0,77 V

I_LED = 0,77 / 220 = 3,50 mA
```

Kết quả phù hợp gần đúng với mức chênh lệch dòng điện của hệ thống là 3,70 mA.

Phép đo không bao gồm tổn hao LM7805 phía trước điểm đo. Đồng hồ vạn năng chưa đủ tốc độ lấy mẫu để xác định chính xác dòng đỉnh và năng lượng riêng cho mỗi lần nhận dạng.

## 7. Kết luận

Firmware v3 triển khai thành công hệ thống điều khiển LED bằng giọng nói tiếng Việt sử dụng TinyML trên nRF52840.

**Kết quả đạt được:**

- Nhận dạng ngoại tuyến, không cần Internet.
- Triển khai DS-CNN INT8 với dung lượng 32,34 KiB.
- Suy luận trung bình 63,13 ms.
- Độ trễ tổng trung bình khoảng 0,756 s.
- Độ trễ sau tiếng nói khoảng 0,429 s.
- Không ghi nhận restart I2S hoặc bỏ block trong phiên log cuối.
- Công suất nền khoảng 15 mW khi LED tắt.

Kiến trúc đa luồng giúp giảm nguy cơ tràn bộ đệm I2S. CMSIS-DSP và CMSIS-NN cải thiện đáng kể tốc độ xử lý mà không thay đổi kiến trúc model.

**Hướng phát triển:**

- Tối ưu thêm thời gian VAD Endpoint Detection.
- Giảm thời gian tính MFCC.
- Cải thiện khả năng nhận dạng trên người nói mới.
- Đánh giá false activation và miss rate trên tập kiểm thử có nhãn.
- Kiểm chứng FP32 và INT8 trên cùng tập test độc lập.
- Xác nhận tổng tài nguyên RAM/Flash của build cuối.
- Đo dòng điện tức thời và năng lượng mỗi lần nhận dạng bằng thiết bị lấy mẫu nhanh.
