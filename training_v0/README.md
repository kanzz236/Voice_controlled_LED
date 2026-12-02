# Bộ chạy lại huấn luyện (training_v0) và lưu lịch sử

Dùng đúng **code v0 và dataset_1s trong `training_v0.zip` của bạn** (5 file trong `src/` giống hệt bản gốc, mình không sửa), thêm:
- cách đặt thư mục để chạy được, và các câu lệnh chạy;
- `tools/log_history.py`: **file lưu lịch sử train** (một dòng mỗi lần chạy + bản sao kết quả);
- `tools/group_eval.py`: tính accuracy **không rò rỉ** (chia theo nhóm), vì cách chia ngẫu nhiên của v0 thường cho số cao hơn thực tế;
- `tools/check_env.py`: kiểm tra thư viện và dữ liệu trước khi chạy.

## 1. Đặt file
Giải nén bộ này **đè lên thư mục `training_v0` của bạn** (chỗ đang có `dataset_1s\` và `src\`). Kết quả:
```
training_v0\
  dataset_1s\            (của bạn, không kèm trong bộ này)
  src\                   model.py preprocessing.py split_dataset.py train.py evaluate.py  (v0 gốc)
  tools\                 check_env.py log_history.py group_eval.py history_utils.py
  history\               (sẽ chứa lịch sử train)
  run_v0.bat  requirements.txt  README.md
  training\              (tự tạo khi chạy: processed\ models\ logs\ evaluation\)
```
**Kiểm tra nhanh đã đúng chỗ chưa:** chạy `dir` trong thư mục đó, phải thấy cả `README.md`, `requirements.txt`, `run_v0.bat`, `src`, `tools` và `dataset_1s`. Nếu thấy thêm một thư mục `training_v0` lồng bên trong thì `cd training_v0` vào tiếp (và nhớ chép `dataset_1s` vào cùng chỗ).

Lý do cần bố cục này: `split_dataset.py` và `train.py` v0 dùng đường dẫn `training/...` tính từ thư mục đang đứng, còn `evaluate.py` đòi nằm ở `<gốc>\training\src\`. Vì vậy **luôn chạy lệnh từ thư mục `training_v0`**, và `run_v0.bat` tự chép `evaluate.py` vào `training\src\`.

## 2. Cài thư viện (một lần)
```
cd C:\đường\dẫn\tới\training_v0
python -m pip install -r requirements.txt
python tools\check_env.py
```

## 3. Chạy
**Cách nhanh (một lệnh).** Trong PowerShell phải có `.\` ở đầu (PowerShell không chạy file ở thư mục hiện tại nếu thiếu):
```
.\run_v0.bat "v0 goc tren dataset_1s"
```
(Trong Command Prompt thì gõ `run_v0.bat "v0 goc tren dataset_1s"`.)
**Hoặc từng bước (PowerShell):**
```
python src\preprocessing.py --data_dir dataset_1s --output_dir training\processed
python src\split_dataset.py
python src\train.py
mkdir training\src -Force; copy src\evaluate.py training\src\evaluate.py -Force
python training\src\evaluate.py
python tools\log_history.py --note "v0 goc, chia ngau nhien theo clip"
python tools\group_eval.py --note "v0 goc, chia theo nhom"

python .\src\preprocessing.py --data_dir .\dataset_1s --output_dir .\training\processed
training_v0\training\processed\mfcc_dataset.npz
python .\tools\train_full.py --profile v2 --cmn --note "v2 + cmn"
```
Chỉ xem cách chia nhóm (nhanh, không cần TensorFlow): `python tools\group_eval.py --dry-run`

**So sánh thêm (đều chia theo nhóm, đều được ghi vào lịch sử):**
```
python tools\group_eval.py --profile v2 --note "model cai tien + augmentation"
python tools\group_eval.py --profile v0 --cmn --note "v0 + tru trung binh MFCC moi clip"
python tools\group_eval.py --profile v2 --cmn --note "v2 + cmn"
```
- `--profile v2`: model DS-CNN cải tiến (`tools\model_v2.py`) + augmentation + class_weight + early stopping theo val_accuracy.
- `--cmn`: trừ trung bình theo thời gian của từng hệ số MFCC trong mỗi clip.
Cột `model_version` và `features` trong lịch sử cho biết lần chạy dùng tổ hợp nào.
Báo cáo của mỗi lần chạy có thêm mục **độ chính xác theo từng nhóm** (từng người/phiên thu), để thấy nhóm nào làm kéo điểm xuống.

**Chạy trên dataset khác (ví dụ dataset mới `spk01`–`spk15`) mà không ghi đè dữ liệu cũ:**
```
python src\preprocessing.py --data_dir "<thư mục dataset_1s mới>" --output_dir training\processed_new
python tools\group_eval.py --data_dir "<thư mục dataset_1s mới>" --npz training\processed_new\mfcc_dataset.npz --profile v2 --cmn --note "dataset moi"
```
`--data_dir` và `--npz` phải cùng một dataset (data_dir dùng để lấy dấu vân tay dataset ghi vào lịch sử).
Đổi `--seed 11` (hoặc 22, 33) để kiểm tra độ ổn định: seed đổi cả cách chia fold lẫn khởi tạo model.

## 4. Accuracy ra ở đâu
| Nơi | Số liệu | Ý nghĩa |
|---|---|---|
| Cuối `evaluate.py` | `Test accuracy` | Chia ngẫu nhiên theo clip, tập test nhỏ (~34 clip) nên dao động nhiều và có thể lạc quan |
| Cuối `group_eval.py` | Accuracy trung bình 5 fold ± độ lệch chuẩn | Mỗi nhóm (người/phiên thu) chỉ ở một phía, đáng tin hơn |
| `history\training_history.csv` | Mọi lần chạy | So sánh theo thời gian |

## 5. File lịch sử `history\training_history.csv`
Mỗi lần chạy `log_history.py` hoặc `group_eval.py` thêm một dòng, gồm: mã lần chạy (`run_id`), ghi chú (`note`), loại (`kind`: `pipeline_v0` hoặc `group_cv`), cách chia (`split`), `accuracy`, `macro_f1`, `test_loss`, số clip mỗi tập, số epoch đã chạy và epoch tốt nhất, `seed`, `epochs_max`, `batch_size`, `learning_rate`, số clip mỗi lớp, **dấu vân tay dataset** (`dataset_fingerprint`), **mã băm từng file code** (`script_hashes`, để biết lần chạy đó dùng phiên bản code nào), phiên bản thư viện (`env`) và thư mục bản sao kết quả (`artifacts`).
Bản sao (`history\runs\<run_id>\`) gồm báo cáo, `test_predictions.csv`, ảnh đường cong và ma trận nhầm lẫn, log từng epoch, `best_model.keras`, `normalization.npz`, `run_info.json`.
Để so sánh hai lần chạy: nếu `dataset_fingerprint` và `script_hashes` giống nhau mà `seed` khác nhau thì chênh lệch đến từ seed.

## 6. Những điều cần biết
- Dataset trong zip này là bản cũ (224 clip: BAT_DEN 52, TAT_DEN 50, unknown 82, Noise 40), tên file có mã phiên thu (`BAT_DEN.72rc4d67 (1).wav`) hoặc tên người (`Quang (3).wav`). `group_eval.py` suy ra **32 nhóm** từ tên file; mã phiên thu dùng chung giữa các lớp nên một nhóm có thể có clip ở nhiều lớp.
- **Mã nhóm gần như trùng với nhãn lớp trong dataset cũ này:** 29/32 nhóm chỉ có một lớp, và nếu chỉ biết mã nhóm rồi đoán lớp chiếm đa số của nhóm thì đúng 204/224 clip (91%). Nghĩa là khi chia ngẫu nhiên, model có thể "nhận ra phiên thu" thay vì nghe nội dung lệnh, nên accuracy cao; chia theo nhóm thì mất đường tắt đó. Muốn đánh giá đáng tin cần dữ liệu mà **mỗi người/phiên thu nói đủ cả 4 lớp**.
- Với dataset này, một số lớp chỉ có vài nhóm (Noise: 5 nhóm), nên mỗi fold test rất nhỏ và nhiễu.
- `train.py` v0 có `SEED = 2026` cố định. Muốn chạy seed khác, sửa dòng đó; mã băm mới sẽ được ghi vào lịch sử.
- **Chưa được thử trên TensorFlow/librosa thật**: mình chỉ kiểm tra cú pháp, chạy `split_dataset.py` v0 gốc, `--dry-run`, và toàn bộ phần ghi lịch sử/báo cáo bằng dữ liệu và kết quả giả. Phần huấn luyện thật (model, `fit`) chưa chạy ở phía mình.
