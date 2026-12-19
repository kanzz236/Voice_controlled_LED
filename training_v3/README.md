# Training v3 – Extended Dataset & Waveform Data Augmentation

## 1. Tổng quan

Training v3 được phát triển từ training v2, giữ nguyên kiến trúc DS-CNN v0.1, mở rộng tập dữ liệu tiếng Việt và khảo sát các mức Waveform Data Augmentation nhằm cải thiện khả năng tổng quát hóa trên người nói mới.

Đây là phiên bản được lựa chọn để lượng tử hóa INT8 và triển khai trên nRF52840.

**Cấu hình:**

- Audio: 16 kHz, mono, 1 giây.
- Input: MFCC (63 × 13) + CMN + Z-score.
- Model: DS-CNN v0.1 (`model_v01.py`, profile `v01`).
- Output: BAT_DEN, TAT_DEN, unknown, Noise.
- Augmentation được lựa chọn: x10.

## 2. Kiến trúc model

| Layer | Output shape |
|---|---|
| Input | 63 × 13 × 1 |
| Conv2D + BN + ReLU6 | 32 × 7 × 24 |
| DS-CNN Block 1 | 32 × 7 × 32 |
| DS-CNN Block 2 | 16 × 4 × 48 |
| DS-CNN Block 3 | 8 × 4 × 64 |
| DS-CNN Block 4 | 8 × 4 × 64 |
| Global Average Pooling | 64 |
| Dropout (0.3) | 64 |
| Dense + Softmax | 4 |

Mỗi DS-CNN Block gồm Depthwise Convolution 3 × 3 và Pointwise Convolution 1 × 1, kết hợp Batch Normalization và ReLU6.

Tổng số tham số: **13.060** (12.260 trainable và 800 non-trainable).

**Tiền xử lý MFCC:** FFT 512, hop 256, Hann tuần hoàn, 128 Mel filters (Slaney), DCT-II trực chuẩn, 13 hệ số, 63 frame. CMN theo từng clip; Z-score sử dụng thống kê của tập train.

## 3. Dataset và Augmentation

Dataset gồm mẫu thu bằng INMP441 và dữ liệu tiếng Việt công khai. Một nguồn bổ sung được sử dụng trong quá trình thử nghiệm là [Audio-Command-Detection-ConvMixer-Model](https://github.com/tuananhwork/Audio-Command-Detection-ConvMixer-Model). Không mặc định toàn bộ dữ liệu công khai được thu bằng cùng microphone.

Các kỹ thuật augmentation được áp dụng trực tiếp trên tín hiệu âm thanh:

- Speed perturbation: 0.88–1.12.
- Pitch shifting: ±2 semitone.
- Tempo perturbation: 0.90–1.12.
- Time shifting: ±200 ms.
- Equalization.
- Reverberation: RT60 từ 0.15–0.60 s.
- Background noise: SNR từ 5–25 dB.

| Class | Original | Augmented (x10) | Total |
|---|---:|---:|---:|
| BAT_DEN | 785 | 7.850 | 8.635 |
| TAT_DEN | 751 | 7.510 | 8.261 |
| unknown | 1.506 | 15.060 | 16.566 |
| Noise | 436 | 0 | 436 |
| **Total** | **3.478** | **30.420** | **33.898** |

x10 nghĩa là 10 biến thể mới cho mỗi clip tiếng nói gốc. Lớp Noise không sinh biến thể riêng, được sử dụng làm ngân hàng nhiễu. Các mẫu augmentation chỉ được đưa vào train cùng mẫu gốc tương ứng; validation và test dùng clip gốc.

Cấu trúc dữ liệu cần có khi chạy lại:

```text
training_v3/
├── dataset_1s/
│   ├── BAT_DEN/
│   ├── TAT_DEN/
│   ├── unknown/
│   └── Noise/
├── src/
├── tools/
├── requirements.txt
├── training/       # Kết quả được tạo khi chạy
├── history/        # Lịch sử thực nghiệm
└── export/         # Model INT8 và các header C
```

Giữ nguyên tên lớp, mã người nói/phiên thu và tên file gốc. Các bản tăng cường được lưu trong `aug_wave/` với hậu tố `_aug_<n>.wav`. Nếu repo không kèm dataset, cần cung cấp dữ liệu WAV hợp lệ trước khi huấn luyện, đồng thời tuân thủ quyền sử dụng dữ liệu gốc.

## 4. Kết quả thực nghiệm

### Group 5-fold Cross Validation

Đánh giá khả năng tổng quát hóa trên các nhóm chưa xuất hiện trong train. Mỗi lần đánh giá sử dụng 3.478 clip gốc làm tổng tập test qua 5 fold; số lượng Dataset trong bảng gồm cả clip tăng cường. Số liệu từ các lượt chạy Windows ngày 03/12/2026.

| Augmentation | Dataset | Accuracy | Std (pp) | Macro F1 |
|---|---:|---:|---:|---:|
| x0 | 3.478 | 69.82% | 5.74 | 68.42% |
| x2 | 9.562 | 73.91% | 4.78 | 73.19% |
| x5 | 18.688 | 75.54% | 5.91 | 74.57% |
| **x10** | **33.898** | **76.88%** | **3.82** | **75.81%** |

V3 x10 có fold thấp nhất 70.16%, cao nhất 80.10%.

### Kiểm tra lại V3 x10 trên Google Colab

| Evaluation | Accuracy | Std (pp) | Macro F1 |
|---|---:|---:|---:|
| Group CV (lần 1) | 77.02% | 4.05 | 75.71% |
| Group CV (lần 2) | 76.80% | 5.33 | 75.98% |
| Random CV (lần 1) | 93.85% | 0.53 | 93.74% |
| Random CV (lần 2) | 93.30% | 0.96 | 93.11% |

Random CV chia theo clip gốc, không tách người nói. Kết quả này không đại diện cho người nói hoàn toàn mới.

### Confusion Matrix – Group CV x10 (Windows)

| Actual / Predicted | BAT_DEN | TAT_DEN | unknown | Noise |
|---|---:|---:|---:|---:|
| BAT_DEN | **582** | 122 | 79 | 2 |
| TAT_DEN | 95 | **566** | 84 | 6 |
| unknown | 155 | 177 | **1.135** | 39 |
| Noise | 8 | 10 | 27 | **391** |

### Precision / Recall – Group CV x10

| Class | Precision | Recall |
|---|---:|---:|
| BAT_DEN | 69.3% | 74.1% |
| TAT_DEN | 64.7% | 75.4% |
| unknown | 85.7% | 75.4% |
| Noise | 89.3% | 89.7% |

Các chỉ số theo lớp được tính từ ma trận gộp; Macro F1 ở bảng CV là trung bình Macro F1 của 5 fold.

## 5. Final Model

| Metric | Result |
|---|---:|
| Dataset (gốc + augmentation) | 33.898 |
| Training samples | 30.510 |
| Validation samples (gốc) | 348 |
| Group Accuracy (Windows) | 76.88% |
| Group Macro F1 (Windows) | 75.81% |
| Random Accuracy (Colab, lần 2) | 93.30% |
| Final Validation Accuracy | 96.26% |
| Epochs (final) | 97 |
| INT8 model size | 32,34 KiB (33.120 byte) |

Training cuối sử dụng phần train mở rộng, giữ khoảng 10% clip gốc làm validation và không đưa biến thể của clip validation vào train. Final Validation Accuracy không phải độ chính xác kiểm thử độc lập hoặc độ chính xác trên người nói mới.

Model và thông số chuẩn hóa được lưu tại `training/models_full/v01_cmn/`. Bản final đã triển khai của lượt chạy `20261208-042527` được sao lưu trong `history/runs/20261208-042527/`.

## 6. Hướng dẫn huấn luyện

Chạy các lệnh sau từ thư mục `training_v3/`. Python và phiên bản TensorFlow phải tương thích; có thể dùng Google Colab GPU hoặc môi trường Python trên máy tính. Không sử dụng `run_v0.bat` để tái tạo các kết quả V3.

### Cài đặt thư viện

```powershell
python -m pip install -r requirements.txt
python .\tools\check_env.py
```

### Waveform Augmentation x10

```powershell
python .\src\augment_waveform.py --data_dir .\dataset_1s --all-speakers --n 10
```

Dùng dataset gốc hoặc dataset đã tạo đúng x10. Script bỏ qua file augmentation đã tồn tại; giảm giá trị `--n` không tự xóa các biến thể cũ. Khi so sánh x0/x2/x5/x10, sử dụng bản riêng của dataset gốc hoặc quản lý các file tăng cường tương ứng để không trộn cấu hình.

### Trích xuất MFCC

```powershell
python .\src\preprocessing.py --data_dir .\dataset_1s --output_dir .\training\processed
```

### Group 5-fold CV

```powershell
python .\tools\group_eval.py --profile v01 --cmn --dry-run
python .\tools\group_eval.py --profile v01 --cmn --note "V3 MFCC13 x10 Group CV"
```

### Random 5-fold CV

```powershell
python .\tools\train_full.py --profile v01 --cmn --note "V3 MFCC13 x10 Random CV"
```

### Train final model

```powershell
python .\tools\train_full.py --profile v01 --cmn --folds 0 --final --note "V3 x10 FINAL"
```

Lịch sử và báo cáo thực nghiệm được lưu tự động vào `history/training_history.csv` và `history/runs/<run_id>/`.

Các tham số mặc định của pipeline v01:

- Seed: 2026.
- Batch size: 16.
- Optimizer: Adam.
- Learning rate: 0.001.
- Epoch tối đa: 150.
- Class weight và early stopping.

## 7. Lượng tử hóa và export firmware

Sau khi huấn luyện cuối, chạy:

```powershell
python .\src\export_c_tables.py --out export --selftest
python .\src\export_tflm.py --model training/models_full/v01_cmn/final_model.keras --norm training/models_full/v01_cmn/normalization.npz --data-file training/processed/mfcc_dataset.npz --out export
```

Nếu xuất lại **đúng model đã triển khai**, thay đường dẫn model và normalization bằng cặp file trong `history/runs/20261208-042527/`, đồng thời dùng đúng NPZ dữ liệu V3 x10. Không lấy ngẫu nhiên một model cũ trong `training/models/`.

| File | Chức năng |
|---|---|
| `model.tflite` | Model TensorFlow Lite INT8 |
| `kws_model_data.h` | Mảng byte chứa model |
| `model_params.h` | Mean/std, scale, zero point và thứ tự lớp |
| `mfcc_tables.h` | Các bảng hệ số Hann, Mel, DCT |
| `test_vector.h` | Dữ liệu âm thanh kiểm thử |
| `chain_expected.h` | Đầu vào/đầu ra mong đợi của smoke test |

Sao chép 6 file vào `firmware_v3/export/` và thực hiện smoke test trước khi chạy microphone. Nếu dùng `--wav` để tạo test vector, cả hai lệnh export phải dùng cùng file WAV 16 kHz.

**Thông số model sau lượng tử hóa:**

| Parameter | Value |
|---|---|
| Input shape | 1 × 63 × 13 × 1 |
| Input dtype | INT8 |
| Output shape | 1 × 4 |
| Output dtype | INT8 |
| INT8 tensors | 23 |
| INT32 tensors | 11 |
| Float tensors | 0 |
| Model size | 32,34 KiB |

So sánh FP32/INT8 trong script export dùng dữ liệu đưa vào script, không phải đánh giá độc lập trên người nói mới.

## 8. Kết luận

Augmentation x10 được lựa chọn vì đạt Group Accuracy và Macro F1 cao nhất trong các mức augmentation khảo sát của V3.

So với V3 x0:

- Group Accuracy: 69.82% → 76.88% (khoảng +7.1 pp).
- Group Macro F1: 68.42% → 75.81% (khoảng +7.4 pp).

So với V2 x5:

- Group Accuracy: 71.42% → 76.88% (+5.46 pp).
- Group Macro F1: 70.37% → 75.81% (+5.44 pp).

Hai phiên bản có dataset khác nhau, nên đây là so sánh tham khảo, không cô lập riêng tác động của augmentation.

V3 x10 đạt khoảng 77% Group CV và 93–94% Random CV, đồng thời có Macro F1 tốt hơn các cấu hình V4–V7 được so sánh trong báo cáo, giữ được MFCC13 phù hợp với tài nguyên nRF52840.

Training V3 x10 được lựa chọn làm phiên bản triển khai chính thức trên firmware_v3.

Hạn chế hiện tại:

- Phân bố dữ liệu giữa các lớp và người nói không đồng đều.
- Khác biệt microphone và môi trường thu âm.
- Mã nhóm được suy ra từ tên file.
- Khả năng dùng chung noise bank giữa các fold chưa được kiểm toán đầy đủ.
- Chưa đánh giá độc lập mức thay đổi Accuracy giữa FP32 và INT8.

Không khẳng định 77% là giới hạn tuyệt đối của mô hình hoặc dataset. Cần tiếp tục kiểm thử độc lập theo người nói và kiểm chứng FP32/INT8 trên cùng tập test.
