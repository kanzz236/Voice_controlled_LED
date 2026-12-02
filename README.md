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
## 4. Kiến trúc mô hình

Dự án sử dụng kiến trúc Depthwise Separable Convolutional Neural Network (DS-CNN), phù hợp với các ứng dụng TinyML trên vi điều khiển có tài nguyên bộ nhớ và khả năng tính toán hạn chế.

Hai phiên bản mô hình được xây dựng để đánh giá sự ảnh hưởng của kiến trúc mạng và phương pháp huấn luyện đến khả năng nhận diện giọng nói.

### 4.1. Model v0 – Baseline DS-CNN

Model v0 là mô hình cơ sở, được thiết kế với số lượng tham số nhỏ và kiến trúc đơn giản để phục vụ thử nghiệm ban đầu trên nRF52840.

**Kiến trúc mạng:**

| Layer | Kernel | Stride | Output shape |
|---|---|---|---|
| Input MFCC | – | – | 63 × 13 × 1 |
| Stem Conv2D | 3 × 3 | 1 × 1 | 63 × 13 × 16 |
| DS-CNN Block 1 | 3 × 3 + 1 × 1 | 1 × 1 | 63 × 13 × 16 |
| DS-CNN Block 2 | 3 × 3 + 1 × 1 | 1 × 1 | 63 × 13 × 24 |
| Global Average Pooling | – | – | 24 |
| Dropout (0.2) | – | – | 24 |
| Dense + Softmax | – | – | 4 |

Mỗi DS-CNN block bao gồm:

1. Depthwise Convolution 3 × 3.
2. Batch Normalization.
3. ReLU Activation.
4. Pointwise Convolution 1 × 1.
5. Batch Normalization.
6. ReLU Activation.

**Đặc điểm:**

- Sử dụng 2 DS-CNN block.
- Tổng số tham số: 1428.
- Trainable parameters: 1252.
- Non-trainable parameters: 176.
- Sử dụng ReLU làm hàm kích hoạt.
- Không sử dụng downsampling trong các lớp convolution.
- Dropout 0.2 để hạn chế overfitting.
- Receptive field theo chiều thời gian: 7 frame.
- Không sử dụng L2 regularization.

**Ưu điểm:**

- Kiến trúc đơn giản, dễ triển khai.
- Số lượng trọng số nhỏ.
- Phù hợp làm baseline để so sánh với các phiên bản cải tiến.

**Hạn chế:**

- Receptive field nhỏ, hạn chế khả năng học đặc trưng âm thanh dài.
- Feature map giữ nguyên kích thước không gian qua các lớp convolution.
- Khả năng biểu diễn đặc trưng phức tạp còn hạn chế.

### 4.2. Model v0.1 – Improved DS-CNN

Model v0.1 được phát triển từ model v0 bằng cách tăng chiều sâu mạng, tăng số lượng filters, mở rộng receptive field và sử dụng downsampling để giảm chi phí tính toán.

**Kiến trúc mạng:**

| Layer | Kernel | Stride | Output shape |
|---|---|---|---|
| Input MFCC | – | – | 63 × 13 × 1 |
| Stem Conv2D | 3 × 3 | 2 × 2 | 32 × 7 × 24 |
| DS-CNN Block 1 | 3 × 3 + 1 × 1 | 1 × 1 | 32 × 7 × 32 |
| DS-CNN Block 2 | 3 × 3 + 1 × 1 | 2 × 2 | 16 × 4 × 48 |
| DS-CNN Block 3 | 3 × 3 + 1 × 1 | 2 × 1 | 8 × 4 × 64 |
| DS-CNN Block 4 | 3 × 3 + 1 × 1 | 1 × 1 | 8 × 4 × 64 |
| Global Average Pooling | – | – | 64 |
| Dropout (0.3) | – | – | 64 |
| Dense + Softmax | – | – | 4 |

**Các cải tiến chính:**

#### Tăng chiều sâu mạng

Tăng số lượng DS-CNN block từ 2 lên 4, đồng thời tăng số filters theo từng block:

- Block 1: 32 filters.
- Block 2: 48 filters.
- Block 3: 64 filters.
- Block 4: 64 filters.

Điều này giúp mô hình có khả năng học các đặc trưng âm thanh phức tạp hơn.

#### Downsampling

Sử dụng stride lớn hơn 1 tại một số lớp convolution để giảm kích thước feature map.

Kích thước không gian của feature map giảm từ 63 × 13 xuống 8 × 4.

Downsampling giúp:

- Giảm chi phí tính toán.
- Giảm kích thước tensor trung gian.
- Mở rộng receptive field.
- Hỗ trợ triển khai trên thiết bị nhúng.

#### ReLU6 Activation

Thay thế ReLU bằng ReLU6:

`ReLU6(x) = min(max(0, x), 6)`

ReLU6 giới hạn miền giá trị đầu ra trong khoảng từ 0 đến 6, thuận lợi cho quá trình lượng tử hóa INT8.

#### Batch Normalization

Giảm momentum của Batch Normalization từ 0.99 xuống 0.9, giúp thống kê trung bình và phương sai cập nhật nhanh hơn trong quá trình huấn luyện.

#### L2 Regularization

Sử dụng L2 regularization với hệ số `1e-4` cho các trọng số convolution và Dense nhằm hạn chế overfitting.

#### Dropout

Tăng dropout từ 0.2 lên 0.3 để tăng khả năng regularization.

#### Receptive Field

Receptive field theo chiều thời gian tăng từ 7 frame lên 35 frame trước Global Average Pooling.

Điều này giúp mô hình khai thác thông tin âm thanh trên khoảng thời gian dài hơn, hỗ trợ phân biệt các lệnh có cấu trúc âm tiết khác nhau.

### 4.3. So sánh kiến trúc hai mô hình

| Thông số | Model v0 | Model v0.1 |
|---|---|---|
| Architecture | DS-CNN | Improved DS-CNN |
| Input shape | 63 × 13 × 1 | 63 × 13 × 1 |
| Stem filters | 16 | 24 |
| DS-CNN blocks | 2 | 4 |
| Block filters | 16, 24 | 32, 48, 64, 64 |
| Total parameters | 1428 | 12452 |
| Trainable parameters | 1252 | 11644 |
| Non-trainable parameters | 176 | 808 |
| Activation | ReLU | ReLU6 |
| Downsampling | No | Yes |
| Final feature map | 63 × 13 × 24 | 8 × 4 × 64 |
| BatchNorm momentum | 0.99 | 0.9 |
| L2 regularization | No | 1e-4 |
| Dropout | 0.2 | 0.3 |
| Temporal receptive field | 7 frames | 35 frames |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Loss function | Sparse Categorical Crossentropy | Sparse Categorical Crossentropy |
| Output activation | Softmax | Softmax |
| Number of classes | 4 | 4 |

### 4.4. So sánh chi phí tính toán

| Thông số | Model v0 | Model v0.1 |
|---|---:|---:|
| Parameters | 1428 | 12452 |
| Convolution + Dense MACs | 877626 | 792832 |
| Largest feature map | 19656 elements | 7168 elements |
| Final feature map | 19656 elements | 2048 elements |

Mặc dù model v0.1 có số lượng tham số lớn hơn, việc sử dụng downsampling giúp giảm kích thước feature map và số phép tính MAC.

Đây là một hướng tối ưu quan trọng đối với TinyML, vì hiệu năng trên vi điều khiển không chỉ phụ thuộc vào số lượng trọng số mà còn phụ thuộc vào chi phí tính toán và bộ nhớ dành cho tensor trung gian.

Các thông số trên được tính lý thuyết từ kiến trúc mạng, chưa bao gồm toàn bộ chi phí thực thi, bộ nhớ tensor arena và các phép toán phụ trợ trên thiết bị.

### 4.5. So sánh phương pháp huấn luyện

Bên cạnh những thay đổi về kiến trúc, profile v0.1 còn sử dụng các kỹ thuật huấn luyện cải tiến.

| Phương pháp | Profile v0 | Profile v01 |
|---|---|---|
| Batch size | 16 | 16 |
| Maximum epochs | 150 | 150 |
| CMN | Optional | Optional |
| MFCC time shifting | No | Yes |
| MFCC frame masking | No | Yes |
| Gaussian noise |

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
