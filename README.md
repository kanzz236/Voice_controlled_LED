# Voice Controlled LED – nRF52840

## 1. Giới thiệu

Dự án điều khiển LED bằng giọng nói trên nền tảng nRF52840, sử dụng TinyML để nhận diện lệnh tiếng Việt trực tiếp trên thiết bị nhúng.

Mô hình phân loại âm thanh thành 4 lớp:

- `BAT_DEN`: Lệnh bật đèn.
- `TAT_DEN`: Lệnh tắt đèn.
- `unknown`: Giọng nói không thuộc các lệnh điều khiển.
- `Noise`: Tiếng ồn môi trường.

## 2. Thông số xử lý âm thanh

| Thông số | Giá trị |
|---|---|
| Sample rate | 16.000 Hz |
| Thời lượng | 1 giây |
| Đặc trưng đầu vào | MFCC |
| Số hệ số MFCC | 13 |
| Kích thước đặc trưng | 63 × 13 |
| Số lớp phân loại | 4 |
| Chuẩn hóa bổ sung | CMN (tùy chọn) |
| Nền tảng huấn luyện | TensorFlow / Keras |
| Thiết bị mục tiêu | nRF52840 |

## 3. Các phiên bản dữ liệu huấn luyện

### training_v0

Phiên bản dữ liệu ban đầu, được sử dụng làm baseline để xây dựng và đánh giá mô hình.

### training_v1

Phiên bản sử dụng dữ liệu thu âm microphone với số lượng mẫu lớn hơn, nhằm cải thiện khả năng nhận diện trong điều kiện thực tế.

### So sánh dataset

| Class | training_v0 | training_v1 |
|---|---:|---:|
| BAT_DEN | 52 | 280 |
| TAT_DEN | 50 | 263 |
| unknown | 82 | 421 |
| Noise | 40 | 120 |
| **Total** | **224** | **1084** |

## 4. Các phiên bản mô hình

| Model | Mô tả |
|---|---|
| v0 | Mô hình baseline ban đầu |
| v0.1 | DS-CNN cải tiến, sử dụng ReLU6, Batch Normalization, class weight và augmentation trên đặc trưng MFCC |

Phiên bản v0.1 được gọi bằng tham số `--profile v01`.

CMN (Cepstral Mean Normalization) được sử dụng để giảm ảnh hưởng của sự khác biệt về đặc trưng âm thanh giữa các bản thu.

## 5. Cấu trúc thư mục huấn luyện

- `training_v0/`: Phiên bản huấn luyện trên dataset ban đầu.
- `training_v1/`: Phiên bản huấn luyện trên dataset microphone.

Trong mỗi phiên bản:

- `dataset_1s/`: Dữ liệu âm thanh WAV.
- `src/`: Mã nguồn tiền xử lý và mô hình.
- `tools/`: Công cụ huấn luyện, đánh giá và quản lý lịch sử.
- `training/processed/`: Dữ liệu MFCC sau tiền xử lý.
- `training/models_full/`: Mô hình cuối cùng sau huấn luyện.
- `history/`: Lịch sử huấn luyện và báo cáo đánh giá.

## 6. Hướng dẫn huấn luyện

### Môi trường

- Python 3.12
- TensorFlow
- NumPy
- Librosa
- SciPy
- SoundFile
- Scikit-learn

### Bước 1: Chọn phiên bản training

`cd training_v0`

Hoặc:

`cd training_v1`

### Bước 2: Tiền xử lý dữ liệu

`python .\src\preprocessing.py --data_dir .\dataset_1s --output_dir .\training\processed`

### Bước 3: Đánh giá Group Cross-Validation

Kiểm tra cách chia nhóm:

`python .\tools\group_eval.py --dry-run`

Model v0:

`python .\tools\group_eval.py --profile v0 --cmn`

Model v0.1:

`python .\tools\group_eval.py --profile v01 --cmn`

### Bước 4: Đánh giá Random Cross-Validation

Model v0:

`python .\tools\train_full.py --profile v0 --cmn`

Model v0.1:

`python .\tools\train_full.py --profile v01 --cmn`

### Bước 5: Huấn luyện mô hình cuối cùng

Model v0:

`python .\tools\train_full.py --profile v0 --cmn --folds 0 --final`

Model v0.1:

`python .\tools\train_full.py --profile v01 --cmn --folds 0 --final`

## 7. Phương pháp đánh giá

### Random 5-Fold Cross-Validation

Chia ngẫu nhiên dữ liệu theo từng clip âm thanh.

Phương pháp này được sử dụng để tham khảo hiệu năng mô hình. Các clip của cùng người nói hoặc phiên thu có thể xuất hiện trong cả tập train và test.

### Group 5-Fold Cross-Validation

Chia dữ liệu theo nhóm người nói hoặc phiên thu, đảm bảo một nhóm không xuất hiện đồng thời trong các tập train, validation và test.

Đây là phương pháp đánh giá chính đối với khả năng tổng quát hóa trên các nhóm chưa xuất hiện trong quá trình huấn luyện.

### Final Training

Huấn luyện mô hình cuối cùng để phục vụ triển khai trên thiết bị nhúng.

Validation accuracy của mô hình final không được sử dụng thay cho kết quả đánh giá trên tập test độc lập.

## 8. Chỉ số đánh giá

- Accuracy
- Macro F1-score
- Precision
- Recall
- Test loss
- Confusion matrix
- Accuracy theo từng nhóm

Kết quả huấn luyện được ghi lại trong `history/training_history.csv`.

## 9. Hướng phát triển

- Mở rộng dữ liệu từ nhiều người nói.
- Tăng cường dữ liệu âm thanh bằng waveform augmentation.
- Cải thiện khả năng nhận diện trong môi trường có tiếng ồn.
- Tối ưu kích thước mô hình và tài nguyên tính toán.
- Đánh giá độ chính xác, độ trễ và mức sử dụng bộ nhớ trên nRF52840.
- Hoàn thiện hệ thống nhận diện giọng nói trực tiếp trên thiết bị nhúng.
