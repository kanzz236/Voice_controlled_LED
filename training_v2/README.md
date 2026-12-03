# Training v2 – Waveform Data Augmentation

## 1. Tổng quan

Training v2 được phát triển từ training v1, giữ nguyên kiến trúc DS-CNN v0.1 và bổ sung Waveform Data Augmentation nhằm cải thiện khả năng nhận diện câu lệnh trên người nói mới, hướng tới triển khai trên nRF52840.

**Cấu hình:**

- Audio: 16 kHz, mono, 1 giây.
- Input: MFCC (63 × 13) + CMN.
- Model: DS-CNN v0.1.
- Output: BAT_DEN, TAT_DEN, unknown, Noise.
- Augmentation được lựa chọn: x5.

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

## 3. Dataset và Augmentation

Các kỹ thuật augmentation được áp dụng trực tiếp trên tín hiệu âm thanh:

- Speed perturbation: 0.88–1.12.
- Pitch shifting: ±2 semitone.
- Tempo perturbation: 0.9–1.12.
- Time shifting: ±200 ms.
- Equalization.
- Reverberation: RT60 từ 0.15–0.6 s.
- Background noise: SNR từ 5–25 dB.

| Class | Original | Augmented (x5) | Total |
|---|---:|---:|---:|
| BAT_DEN | 280 | 1.400 | 1.680 |
| TAT_DEN | 263 | 1.315 | 1.578 |
| unknown | 421 | 2.105 | 2.526 |
| Noise | 120 | 0 | 120 |
| **Total** | **1.084** | **4.820** | **5.904** |

Lớp Noise không được augmentation. Các mẫu sinh thêm chỉ được sử dụng trong tập train theo thiết kế phân chia dữ liệu; validation và test sử dụng mẫu gốc.

## 4. Kết quả thực nghiệm

### Group 5-fold Cross Validation

Đánh giá khả năng tổng quát hóa trên các nhóm chưa xuất hiện trong tập train.

| Augmentation | Dataset | Accuracy | Std | Macro F1 |
|---|---:|---:|---:|---:|
| x0 (training v1) | 1.084 | 63.60% | 6.25% | 64.02% |
| x2 | 3.012 | 66.23% | 6.79% | 66.11% |
| **x5** | **5.904** | **71.42%** | **7.87%** | **70.37%** |
| x6 | 6.868 | 66.37% | 6.62% | 65.41% |
| x10 | 10.724 | 68.91% | 7.45% | 68.28% |

### Random 5-fold Cross Validation

| Augmentation | Accuracy | Macro F1 |
|---|---:|---:|
| x0 (training v1) | 88.56% | 88.69% |
| x2 | 87.45% | 86.72% |
| x5 | 84.50% | 84.04% |

### Confusion Matrix – Group CV x5

| Actual / Predicted | BAT_DEN | TAT_DEN | unknown | Noise |
|---|---:|---:|---:|---:|
| BAT_DEN | **222** | 16 | 42 | 0 |
| TAT_DEN | 32 | **177** | 51 | 3 |
| unknown | 62 | 54 | **286** | 19 |
| Noise | 7 | 2 | 27 | **84** |

### Recall – Group CV

| Class | Training v1 | Training v2 (x5) |
|---|---:|---:|
| BAT_DEN | 72.9% | 79.3% |
| TAT_DEN | 55.1% | 67.3% |
| unknown | 57.0% | 67.9% |
| Noise | 83.3% | 70.0% |

## 5. Final Model

| Metric | Result |
|---|---:|
| Dataset | 5.904 |
| Training samples | 5.310 |
| Validation samples | 109 |
| Group Accuracy | 71.42% |
| Group Macro F1 | 70.37% |
| Random Accuracy | 84.50% |
| Final Validation Accuracy | 87.16% |

Model được lưu tại `training/models_full/v01_cmn/`.

Final Validation Accuracy không đại diện cho độ chính xác trên người nói mới.

## 6. Hướng dẫn huấn luyện

### Cài đặt thư viện

```powershell
python -m pip install -r requirements.txt
```

### Waveform Augmentation x5

```powershell
python .\src\augment_waveform.py --data_dir .\dataset_1s --all-speakers --n 5
```

### Trích xuất MFCC

```powershell
python .\src\preprocessing.py --data_dir .\dataset_1s --output_dir .\training\processed
```

### Group 5-fold CV

```powershell
python .\tools\group_eval.py --profile v01 --cmn
```

### Random 5-fold CV

```powershell
python .\tools\train_full.py --profile v01 --cmn
```

### Train final model

```powershell
python .\tools\train_full.py --profile v01 --cmn --folds 0 --final
```

Lịch sử và báo cáo thực nghiệm được lưu trong `history/`.

## 7. Kết luận

Augmentation x5 được lựa chọn vì đạt Group Accuracy và Macro F1 cao nhất trong các cấu hình đã thử.

So với training v1:

- Group Accuracy: 63.60% → 71.42% (+7.82 pp).
- Group Macro F1: 64.02% → 70.37% (+6.35 pp).
- Khoảng cách Random CV và Group CV: 24.96 → 13.08 pp.

Training v2 cải thiện khả năng tổng quát hóa theo Group CV mà không thay đổi kiến trúc model.

Hạn chế hiện tại là sự mất cân bằng lớp Noise, tỷ lệ nhận nhầm câu lệnh và nguồn noise augmentation chưa được xác minh hoàn toàn về data leakage. Cần kiểm thử độc lập trên người nói mới và thiết bị nRF52840.
