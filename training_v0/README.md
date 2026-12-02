# Training v0 – Original Dataset

## 1. Dataset

Phiên bản dữ liệu ban đầu gồm 224 clip âm thanh, được sử dụng để xây dựng baseline và đánh giá hiệu quả của model v0 và v0.1.

| Class | Number of clips |
|---|---:|
| BAT_DEN | 52 |
| TAT_DEN | 50 |
| unknown | 82 |
| Noise | 40 |
| **Total** | **224** |

## 2. Model configuration

- Model v0: Baseline DS-CNN.
- Model v0.1: Improved DS-CNN.
- Input: MFCC (63 × 13 × 1).
- CMN: Enabled.
- Output: 4 classes.

Chi tiết kiến trúc hai mô hình được trình bày tại [README chính](../README.md).

## 3. Random 5-Fold Cross-Validation

### Model v0

```powershell
python .\tools\train_full.py --profile v0 --cmn --note "training_v0 - 224 clips - v0 + cmn"
```

### Model v0.1

```powershell
python .\tools\train_full.py --profile v01 --cmn --note "training_v0 - 224 clips - v01 + cmn"
```

### Evaluation results

| Metric | Model v0 | Model v0.1 |
|---|---:|---:|
| Mean accuracy | 64.72% | **88.86%** |
| Standard deviation | 15.52% | **3.68%** |
| Minimum fold accuracy | 37.78% | **84.44%** |
| Maximum fold accuracy | 80.00% | **93.18%** |
| Overall accuracy | 64.73% | **88.84%** |
| Mean Macro F1 | 0.6079 | **0.8964** |

### Confusion Matrix – Model v0

Rows: Actual labels. Columns: Predicted labels.

| Actual / Predicted | BAT_DEN | TAT_DEN | unknown | Noise |
|---|---:|---:|---:|---:|
| BAT_DEN | **21** | 3 | 28 | 0 |
| TAT_DEN | 2 | **27** | 20 | 1 |
| unknown | 2 | 12 | **67** | 1 |
| Noise | 1 | 0 | 9 | **30** |

### Confusion Matrix – Model v0.1

| Actual / Predicted | BAT_DEN | TAT_DEN | unknown | Noise |
|---|---:|---:|---:|---:|
| BAT_DEN | **48** | 0 | 4 | 0 |
| TAT_DEN | 2 | **44** | 4 | 0 |
| unknown | 6 | 7 | **69** | 0 |
| Noise | 1 | 1 | 0 | **38** |

### Precision and Recall

| Class | v0 Precision | v0 Recall | v0.1 Precision | v0.1 Recall |
|---|---:|---:|---:|---:|
| BAT_DEN | 0.808 | 0.404 | 0.842 | 0.923 |
| TAT_DEN | 0.643 | 0.540 | 0.846 | 0.880 |
| unknown | 0.540 | 0.817 | 0.896 | 0.841 |
| Noise | 0.938 | 0.750 | 1.000 | 0.950 |

## 4. Final Training

### Model v0

```powershell
python .\tools\train_full.py --profile v0 --cmn --folds 0 --final --note "training_v0 - dataset 224 clips - v0 + cmn final"
```

### Model v0.1

```powershell
python .\tools\train_full.py --profile v01 --cmn --folds 0 --final --note "training_v0 - 224 clips - v01 + cmn final"
```

### Final training results

| Metric | Model v0 | Model v0.1 |
|---|---:|---:|
| Total samples | 224 | 224 |
| Training samples | 201 | 201 |
| Validation samples | 23 | 23 |
| Validation accuracy | 82.61% | **95.65%** |

### Saved models

- `training/models_full/v0_cmn/`
- `training/models_full/v01_cmn/`

Validation accuracy chỉ được sử dụng để theo dõi quá trình huấn luyện và lựa chọn trọng số, không đại diện cho độ chính xác trên người nói mới.

## 5. Analysis

Model v0.1 đạt kết quả tốt hơn model v0 trên cùng dataset:

- Mean accuracy tăng 24.14 điểm phần trăm.
- Macro F1 tăng từ 0.6079 lên 0.8964.
- Standard deviation giảm từ 15.52% xuống 3.68%.
- Recall của BAT_DEN tăng từ 40.4% lên 92.3%.
- Recall của TAT_DEN tăng từ 54.0% lên 88.0%.
- Giảm đáng kể số lệnh điều khiển bị phân loại nhầm thành unknown.

Kết quả cho thấy cấu hình v0.1 cải thiện khả năng phân loại và độ ổn định giữa các fold.

Tuy nhiên, Random Cross-Validation chia dữ liệu theo clip, không tách biệt hoàn toàn người nói hoặc phiên thu. Vì vậy, kết quả chưa đủ để kết luận khả năng tổng quát hóa trên người nói mới.

## 6. Training history

- `history/training_history.csv`
- `history/runs/20261127-125429/random_cv_report.txt`
- `history/runs/20261127-130020/random_cv_report.txt`

## 7. Conclusion

Training v0 được sử dụng làm baseline cho các phiên bản dataset tiếp theo.

Model v0.1 kết hợp CMN đạt Mean Random CV Accuracy 88.86% và Mean Macro F1 0.8964 trên dataset 224 clip.

Các phiên bản tiếp theo tập trung mở rộng dữ liệu microphone và đánh giá khả năng tổng quát hóa bằng Group Cross-Validation.
