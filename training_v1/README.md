# Training v1 – Microphone Dataset

## 1. Dataset

Training v1 sử dụng dataset microphone gồm 1084 clip âm thanh và 78 nhóm được xác định từ tên file.

Dataset được sử dụng để đánh giá model v0.1 trong điều kiện thu âm đa dạng hơn và nghiên cứu khả năng tổng quát hóa trên các nhóm chưa xuất hiện trong tập huấn luyện.

| Class | Number of clips | Number of groups |
|---|---:|---:|
| BAT_DEN | 280 | 21 |
| TAT_DEN | 263 | 23 |
| unknown | 421 | 53 |
| Noise | 120 | 8 |
| **Total** | **1084** | **78** |

Một nhóm có thể xuất hiện ở nhiều lớp, vì vậy tổng số nhóm theo từng lớp không bằng số nhóm duy nhất của dataset.

## 2. Model configuration

- Model: Improved DS-CNN v0.1.
- Profile: `v01`.
- Input: MFCC (63 × 13 × 1).
- CMN: Enabled.
- Output: 4 classes.
- Online MFCC augmentation: Enabled.
- Class weighting: Enabled.

Chi tiết kiến trúc mô hình được trình bày tại [README chính](../README.md).

## 3. Group 5-Fold Cross-Validation

### Training command

```powershell
python .\tools\group_eval.py --profile v01 --cmn
```

Group Cross-Validation đảm bảo các nhóm được xác định từ tên file không xuất hiện đồng thời trong tập train, validation và test.

Phương pháp này được sử dụng để đánh giá khả năng tổng quát hóa trên các nhóm chưa xuất hiện trong quá trình huấn luyện.

### Evaluation results

| Metric | Result |
|---|---:|
| Mean accuracy | 63.60% |
| Standard deviation | 6.25% |
| Minimum fold accuracy | 54.35% |
| Maximum fold accuracy | 70.77% |
| Overall accuracy | 63.56% |
| Mean Macro F1 | 0.6402 |

### Confusion Matrix

Rows: Actual labels. Columns: Predicted labels.

| Actual / Predicted | BAT_DEN | TAT_DEN | unknown | Noise |
|---|---:|---:|---:|---:|
| BAT_DEN | **204** | 26 | 49 | 1 |
| TAT_DEN | 32 | **145** | 81 | 5 |
| unknown | 62 | 76 | **240** | 43 |
| Noise | 2 | 0 | 18 | **100** |

### Precision and Recall

| Class | Precision | Recall | Support |
|---|---:|---:|---:|
| BAT_DEN | 0.680 | 0.729 | 280 |
| TAT_DEN | 0.587 | 0.551 | 263 |
| unknown | 0.619 | 0.570 | 421 |
| Noise | 0.671 | 0.833 | 120 |

## 4. Random 5-Fold Cross-Validation

### Training command

```powershell
python .\tools\train_full.py --profile v01 --cmn --note "training_v1 - microphone dataset - v01 + cmn"
```

### Evaluation results

| Metric | Result |
|---|---:|
| Mean accuracy | 88.56% |
| Standard deviation | 0.91% |
| Minimum fold accuracy | 87.04% |
| Maximum fold accuracy | 89.40% |
| Overall accuracy | 88.56% |
| Mean Macro F1 | 0.8869 |

### Confusion Matrix

| Actual / Predicted | BAT_DEN | TAT_DEN | unknown | Noise |
|---|---:|---:|---:|---:|
| BAT_DEN | **263** | 7 | 10 | 0 |
| TAT_DEN | 3 | **242** | 15 | 3 |
| unknown | 27 | 32 | **347** | 15 |
| Noise | 1 | 1 | 10 | **108** |

### Precision and Recall

| Class | Precision | Recall | Support |
|---|---:|---:|---:|
| BAT_DEN | 0.895 | 0.939 | 280 |
| TAT_DEN | 0.858 | 0.920 | 263 |
| unknown | 0.908 | 0.824 | 421 |
| Noise | 0.857 | 0.900 | 120 |

## 5. Final Training

### Training command

```powershell
python .\tools\train_full.py --profile v01 --cmn --folds 0 --final --note "training_v1 - v01 + cmn final"
```

### Training results

| Metric | Result |
|---|---:|
| Total samples | 1084 |
| Training samples | 975 |
| Validation samples | 109 |
| Validation accuracy | 89.91% |

### Saved model

`training/models_full/v01_cmn/`

Validation accuracy không đại diện cho độ chính xác trên người nói mới vì tập validation được chia ngẫu nhiên theo clip.

## 6. Comparison of Evaluation Methods

| Metric | Random 5-Fold | Group 5-Fold |
|---|---:|---:|
| Mean accuracy | 88.56% | 63.60% |
| Standard deviation | 0.91% | 6.25% |
| Overall accuracy | 88.56% | 63.56% |
| Mean Macro F1 | 0.8869 | 0.6402 |
| BAT_DEN Recall | 93.9% | 72.9% |
| TAT_DEN Recall | 92.0% | 55.1% |
| unknown Recall | 82.4% | 57.0% |
| Noise Recall | 90.0% | 83.3% |

Chênh lệch Mean Accuracy giữa Random CV và Group CV là 24.96 điểm phần trăm.

Kết quả cho thấy mô hình đạt độ chính xác cao khi chia ngẫu nhiên theo clip nhưng gặp khó khăn hơn khi nhận diện các nhóm chưa xuất hiện trong tập huấn luyện.

## 7. Comparison with Training v0

So sánh cùng model v0.1 kết hợp CMN:

| Metric | Training v0 | Training v1 |
|---|---:|---:|
| Dataset size | 224 | 1084 |
| Random CV mean accuracy | 88.86% | 88.56% |
| Random CV standard deviation | 3.68% | 0.91% |
| Random CV Macro F1 | 0.8964 | 0.8869 |
| Group CV mean accuracy | Not reported | 63.60% |
| Final validation accuracy | 95.65% | 89.91% |

Dataset tăng khoảng 4.84 lần so với training v0.

Random CV Accuracy gần như được duy trì, đồng thời độ biến động giữa các fold giảm đáng kể.

Do hai phiên bản sử dụng dataset khác nhau, không thể kết luận trực tiếp rằng việc giảm validation accuracy đồng nghĩa với chất lượng mô hình giảm.

## 8. Analysis and Limitations

- Model có khả năng nhận diện tốt trên dữ liệu được chia ngẫu nhiên theo clip.
- Khả năng tổng quát hóa trên nhóm mới vẫn còn hạn chế.
- TAT_DEN là lớp có Recall thấp nhất trong Group CV.
- Một số mẫu unknown bị nhận diện nhầm thành lệnh điều khiển.
- Kết quả Group CV phụ thuộc vào độ chính xác của việc xác định nhóm từ tên file.
- Cần xác minh mỗi người nói chỉ thuộc một nhóm trước khi khẳng định đây là đánh giá speaker-independent.

Group Cross-Validation được ưu tiên làm tiêu chí đánh giá khả năng tổng quát hóa của các phiên bản tiếp theo.

## 9. Training history

- `history/training_history.csv`
- `history/runs/20261127-134644/group_cv_report.txt`

## 10. Conclusion

Training v1 đạt:

- Random CV Accuracy: 88.56%.
- Group CV Accuracy: 63.60%.
- Final Validation Accuracy: 89.91%.

Các kết quả cho thấy cần tiếp tục cải thiện khả năng nhận diện trên nhóm mới, đặc biệt đối với TAT_DEN và unknown.

Hướng phát triển tiếp theo là tăng cường dữ liệu bằng waveform augmentation, cải thiện tính đa dạng của dữ liệu thu âm và đánh giá mô hình bằng cùng phương pháp Group Cross-Validation.
