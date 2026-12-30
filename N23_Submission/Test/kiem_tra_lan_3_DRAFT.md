> **TRẠNG THÁI: BẢN DỰ THẢO CẦN NHÓM XÁC NHẬN — KHÔNG PHẢI BẢN GỐC ĐÃ NỘP.** Nội dung được tổng hợp từ tài liệu hiện có. Trước khi nộp, nhóm phải kiểm tra lại số liệu, nguồn, thành viên, nhánh/SHA, PR và các ô xác nhận; không dùng file này để thay thế bản KT3 gốc nếu giảng viên yêu cầu giữ nguyên lịch sử.

# BÀI KIỂM TRA LẦN 3 — NHÓM 23
## Multi-label Classification of Cardiac Abnormalities from 12-Lead ECG

- Học phần: Học máy trong Y tế (ET4248)
- Giảng viên: TS. Hoàng Quang Huy; TS. Trần Anh Vũ
- Nhánh nghiên cứu: ECG Multi-label Classification
- Thành viên (MSSV/alias): 202414832; 202414873
- Đề tài: `ecg-multilabel-classification`
- Trạng thái tài liệu: Bản hoàn thiện nội dung trên cơ sở hồ sơ KT2, mã nguồn và artifacts đã kiểm tra; các bằng chứng Git/PR/KT1 và kết quả review của lớp chưa có trong bộ hồ sơ được cung cấp.

> **Phạm vi và nguyên tắc báo cáo.** Báo cáo này chỉ trình bày đề tài phân loại ECG đa nhãn của Nhóm 23. Hai nhánh Diagnostic (1D CNN, 5 nhãn) và Rhythm (Random Forest, 12 nhãn) được đánh giá riêng. Các số liệu full-fold trong phần A/E lấy từ artifacts của hai lần chạy được chọn và đã được đối chiếu lại từ `test_predictions.npz`; không trộn với kết quả pilot 100 bản ghi trong KT2. Những thông tin không thể xác minh từ archive (SHA, PR, người review, ngày hoàn thành, clean-clone run, kết quả công cụ review của lớp) được ghi rõ là chưa có bằng chứng, không tự tạo.

---

## 0. NỐI BÀI KIỂM TRA 1 VÀ 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung/hiện trạng ở KT3 | Bằng chứng hiện có | Phần còn thiếu |
|---|---|---|---|---|
| Bài toán, quần thể, X, Y | KT2, mục Problem Definition; KT1 chưa có trong bộ hồ sơ | Phân loại đa nhãn từ ECG 12 chuyển đạo của PTB-XL. Diagnostic: dạng sóng 12 kênh → NORM, MI, STTC, CD, HYP. Rhythm: vector đặc trưng ECG → SR, AFIB, STACH, SARRH, SBRAD, PACE, SVARR, BIGU, AFLT, SVTAC, PSVT, TRIGU. | `ECG_Project_Report(3).pptx`; `src/data.py`; `src/features.py`; artifacts đã chọn. | Đối chiếu nguyên văn quần thể và X/Y đã nộp ở KT1. |
| Metric và chi phí FP/FN | KT2; KT1 chưa có | Báo cáo Precision, Recall, F1 (Macro/Micro), Hamming Loss, AUROC/AUPRC và kết quả từng nhãn. Macro-F1 được dùng để quan sát mức cân bằng giữa nhãn; Micro-F1 phản ánh tổng thể theo số quyết định. | `src/metrics.py`; `per_label_metrics.csv`; `metrics.json`. | Chưa có bằng chứng để khẳng định metric chính và lập luận chi phí FP/FN trùng cam kết KT1. Cần chép nguyên văn KT1 nếu có. |
| Research gaps | KT2 và báo cáo dự án | Các khoảng trống được xử lý một phần: xây dựng hai pipeline riêng; patient-level split; đánh giá từng nhãn; lựa chọn threshold trên Validation. Chưa giải quyết external validation, độ ổn định trên cơ sở dữ liệu độc lập và hiệu năng nhãn hiếm Rhythm. | `src/data.py`, `src/models.py`, `src/metrics.py`; artifacts Diagnostic/Rhythm. | Đối chiếu từng gap nguyên văn trong KT1/KT2 và gắn kết quả cụ thể. |
| Baseline | KT2 | KT2 trình bày pilot 100 bản ghi: CNN Macro-F1 0.5550, Micro-F1 0.6020, Hamming Loss 0.2484; RF Macro-F1 0.1793, Micro-F1 0.6859, Hamming Loss 0.0657. Các kết quả này là pilot, không phải full test. | `ECG_Project_Report(3).pptx`, phần kết quả pilot. | Cần xác nhận mô hình baseline đã cam kết trong KT1 và bảng output gốc tương ứng. |
| Chia tập và leakage | KT2/README/mã nguồn | Dùng `strat_fold`: Train folds 1–8, Validation fold 9, Test fold 10; kiểm tra `patient_id` giữa các tập. | `src/data.py`, `src/models.py`, `check_patient_leakage.py`; metadata của artifacts. | Cần lưu log chạy kiểm tra và trích `file:line` từ clone cuối. |
| Giảm nguy cơ theo PROBAST+AI | KT2 | Đã có một số kiểm soát: split theo bệnh nhân, ngưỡng theo Validation, cố định random seed trong cấu hình; vẫn còn nguy cơ về tính đại diện, định nghĩa nhãn Rhythm, mất cân bằng và thiếu external validation. | `src/data.py`, `src/models.py`, `src/metrics.py`, README. | Cần ánh xạ từng khuyến nghị KT2 C3 vào bằng chứng file:dòng/commit. |

**Nhận xét:** KT3 không thay thế KT1 hoặc KT2. Do bản KT1 gốc và SHA nộp KT2 chưa nằm trong bộ hồ sơ kiểm tra hiện tại, nhóm không kết luận rằng toàn bộ cam kết ban đầu đã được đối chiếu đầy đủ. Đây là giới hạn về truy vết hồ sơ, không phải căn cứ để suy đoán nội dung đã nộp.

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi/đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Phân biệt rõ kết quả pilot 100 bản ghi trong KT2 với hai lần chạy full-fold được lưu artifacts. | KT2 → KT3 | Tránh dùng số pilot như kết quả đánh giá cuối. | KT2 slides; `artifacts/cnn1d_20261208_120446_86d9ed/`; `artifacts/random_forest_20261208_142040_a4432b/`. |
| 2 | Báo cáo hai cohort Diagnostic và Rhythm riêng, không dùng chung số lượng mẫu. | Báo cáo trước | Hai nhánh có tiêu chí lọc và số lượng mẫu khác nhau. | `experiment_metadata.json` của từng run. |
| 3 | Làm rõ tín hiệu trong artifacts được lấy mẫu 100 Hz; không tuyên bố áp dụng notch 50 Hz ở tần số này. | Mô tả preprocessing | Với fs = 100 Hz, Nyquist = 50 Hz; notch đúng tại 50 Hz không phải cấu hình khả thi để khẳng định đã dùng. | Metadata run; `src/signal.py`. |
| 4 | Làm rõ threshold của từng nhãn được chọn trên Validation, sau đó áp dụng trên Test. | Mô tả đánh giá | Hạn chế tối ưu ngưỡng trên tập kiểm thử. | `src/metrics.py`, `src/models.py`, per-label metrics. |
| 5 | Không diễn giải `rhythm==1` mặc nhiên là chẩn đoán loạn nhịp bệnh lý. | Định nghĩa kết cục | Cờ Rhythm trong metadata là phân loại statement; cần thận trọng khi diễn giải lâm sàng. | README; `src/data.py`; SCP statements. |
| 6 | Không đưa kết quả P-Morph missingness vào báo cáo này. | Phạm vi đề tài | P-Morph là phân tích khác, không thuộc bài toán phân loại đa nhãn đang được xác nhận. | Tên đề tài, KT2 và cấu trúc pipeline ECG. |

---

## A. PIPELINE END-TO-END VÀ TÍNH TÁI LẬP

### A1. Bản đồ pipeline

```mermaid
flowchart TD
    A["PTB-XL metadata + WFDB records"] --> B["Load metadata, patient_id, strat_fold, SCP codes"]
    B --> C["Build two independent target tables"]
    C --> D["Patient-level split: folds 1–8 / 9 / 10"]
    D --> E["Load 12-lead ECG and preprocess"]
    E --> F["Diagnostic branch: 12-lead waveform"]
    E --> G["Rhythm branch: engineered ECG features"]
    F --> H["1D CNN: 5 labels"]
    G --> I["Random Forest: 12 labels"]
    H --> J["Threshold selection on Validation"]
    I --> K["Threshold selection on Validation"]
    J --> L["Test evaluation and per-label metrics"]
    K --> L
    L --> M["Artifacts, analysis, XAI and research interface"]
```

Sơ đồ mô tả luồng xử lý được hỗ trợ bởi mã nguồn và artifacts. Nó không tự chứng minh rằng một clone sạch đã chạy lại thành công toàn bộ pipeline.

| Bước | Script/module | Đầu vào | Đầu ra | Bằng chứng/trạng thái |
|---|---|---|---|---|
| Nạp metadata | `src/data.py` | `ptbxl_database.csv`, `scp_statements.csv` | Metadata có `patient_id`, `strat_fold`, `scp_codes` | Có module; cần log clean-clone. |
| Tạo nhãn | `src/data.py` | SCP codes và mapping | Bảng nhãn Diagnostic/Rhythm | Có mã; cần lưu bảng prevalence theo phiên bản. |
| Chia tập | `src/data.py`, `src/models.py` | `patient_id`, `strat_fold` | Train 1–8, Validation 9, Test 10 | Có logic kiểm tra patient overlap; cần log thực thi. |
| Đọc/lọc ECG | `src/signal.py` | WFDB, 12 leads, fs | Tín hiệu đã lọc | Có mã; artifacts đang xét dùng 100 Hz. |
| Trích đặc trưng | `src/features.py` | ECG 12 chuyển đạo | Feature vector cho Rhythm | Có mã; 111 đặc trưng ở run RF được chọn. |
| Huấn luyện Diagnostic | `src/models.py` | Tín hiệu 12 × 1000 và 5 nhãn | CNN checkpoint/predictions | Có artifacts full-fold. |
| Huấn luyện Rhythm | `src/models.py` | Feature matrix và 12 nhãn | RF predictions | Có artifacts full-fold. |
| Chọn threshold | `src/metrics.py`, `src/models.py` | Xác suất Validation | Threshold riêng từng nhãn | Có threshold trong per-label metrics. |
| Đánh giá | `src/metrics.py` | Nhãn thật và dự đoán Test | Metrics tổng hợp và từng nhãn | Có `metrics.json`, `per_label_metrics.csv`, `test_predictions.npz`. |

### A2. Điểm kiểm soát trong pipeline

| Bước phụ thuộc dữ liệu | Cách kiểm soát được xác định | Tập được phép dùng | Bằng chứng hiện có | Trạng thái |
|---|---|---|---|---|
| Chia fold | Dùng `strat_fold` chính thức; tách theo `patient_id` | Theo fold đã quy định | `src/data.py`, `src/models.py`, `check_patient_leakage.py` | Có mã; cần lưu log/assert từ clone cuối. |
| Chuẩn hóa tín hiệu | Tham số chuẩn hóa phải được ước lượng từ Train và áp dụng sang Validation/Test | Train only | Cấu hình preprocessing và pipeline | Cần trích file:dòng và xác minh trực tiếp trong clone cuối. |
| Imputation đặc trưng RF | Median imputation nằm trong quy trình fit của mô hình | Train only | Cấu hình RF/artifact metadata | Cần xác nhận phiên bản pipeline cuối và file:dòng. |
| Trích/chọn đặc trưng | Feature schema cố định theo cấu hình run; không chọn dựa trên Test | Train/Validation theo bước cụ thể | `src/features.py`, metadata run | Cần log cấu hình và kiểm tra lại mọi bước lựa chọn. |
| Chọn siêu tham số | Không dùng Test để chọn mô hình | Train/Validation | Experiment metadata | Cần lưu log tìm kiếm/tuning đầy đủ nếu có. |
| Chọn threshold | Tối ưu threshold theo F1 trên Validation; không chọn lại theo Test | Validation only | `per_label_metrics.csv`, `src/metrics.py` | Được phản ánh trong artifacts. |

**Patient-level leakage:** thiết kế chia tập dùng `patient_id` và kiểm tra giao nhau giữa các tập. Tuy nhiên, báo cáo này không thay thế log kiểm thử. Trước khi nộp, nhóm cần chạy `check_patient_leakage.py` trên đúng metadata và lưu stdout; đồng thời trích dòng mã kiểm tra từ clone cuối. Không đưa `patient_id` vào predictor.

**T0:** thời điểm T0 của bài toán là khi bản ghi ECG 12 chuyển đạo đã được thu nhận đủ 10 giây và sẵn sàng đưa vào pipeline. Tín hiệu ECG, sampling rate và các đặc trưng tính trực tiếp từ chính bản ghi này có thể dùng sau T0. `patient_id`, `ecg_id`, `strat_fold` là metadata phục vụ quản lý/chia tập, không phải predictor. Nhãn mục tiêu chỉ dùng làm outcome khi huấn luyện/đánh giá, không được đưa vào X.

### A3. Tái lập từ clone sạch

Các artifacts được kiểm tra cho thấy kết quả full-fold đã được lưu. Tuy nhiên, archive mã nguồn không chứa `.git` và hồ sơ hiện tại không có log chạy lại từ clone sạch kèm môi trường cố định, phần cứng và thời gian chạy. Vì vậy, nhóm chưa tuyên bố đã đạt kiểm chứng clean-clone.

| Hạng mục | Thông tin hiện có | Kết luận |
|---|---|---|
| Python/dependencies | `requirements.txt` có trong source package; chưa có lock/freeze đầy đủ gắn với hai run | Chưa đủ để tái lập môi trường chính xác. |
| Random seed | Run metadata/cấu hình thể hiện seed 42 cho RF; cần đối chiếu cấu hình CNN và mọi bước ngẫu nhiên | Chưa đủ để khẳng định toàn bộ pipeline deterministic. |
| Hardware/runtime | Không có log runtime/phần cứng đầy đủ trong hồ sơ được kiểm tra | Chưa xác minh. |
| Full-fold artifacts | CNN và RF có `metrics.json`, `experiment_metadata.json`, `per_label_metrics.csv`, `test_predictions.npz` | Có thể truy xuất kết quả đã lưu. |
| Clean-clone rerun | Chưa có log | Chưa xác minh. |

**Hai run full-fold được chọn để báo cáo:**
- Diagnostic CNN: `artifacts/cnn1d_20261208_120446_86d9ed/`
- Rhythm RF: `artifacts/random_forest_20261208_142040_a4432b/`

Khi hoàn tất clean-clone, cần ghi rõ SHA, lệnh chạy, phiên bản Python, `pip freeze`, hệ điều hành, CPU/GPU, thời gian chạy và bảng đối chiếu metrics. Không dùng việc mở được giao diện Streamlit làm bằng chứng pipeline huấn luyện và đánh giá đã tái lập.

---

## B. REVIEW

### B1. Review tự động bằng công cụ của học phần

Rubric yêu cầu chạy `scripts/validate_submission.py` và `review_project.py --milestone <m4|final> --online`. Trong archive mã nguồn ECG đã kiểm tra, không tìm thấy hai công cụ review của học phần. Vì vậy, nhóm không ghi nhận kết quả xanh/vàng/đỏ, không ghi SHA được review và không khẳng định đã chạy review tự động.

| Công cụ | Kết quả kiểm tra hồ sơ | Kết luận |
|---|---|---|
| `scripts/validate_submission.py` | Không có trong archive ECG được kiểm tra | Chưa có bằng chứng chạy. |
| `review_project.py` | Không có trong archive ECG được kiểm tra | Chưa có bằng chứng chạy. |
| `scripts/validate_ecg_batch.py` | Có trong source package | Kiểm tra batch ECG; không thay thế validator/reviewer của học phần. |
| `check_patient_leakage.py` | Có trong source package | Hỗ trợ kiểm tra patient overlap; cần lưu log thực thi. |

### B2. Xử lý phát hiện từ review kỹ thuật nội bộ

Bảng dưới đây là tự rà soát tĩnh từ source package/README và artifacts. Đây không phải kết quả `review_project.py`; chưa có commit sửa tương ứng nên không ghi nhận là lỗi đã được khắc phục.

| Mã nội bộ | Phát hiện | Đánh giá | Hành động cần thực hiện |
|---|---|---|---|
| R1 | Dependency chưa được khóa đầy đủ bằng lock/freeze gắn với lần chạy | Rủi ro tái lập | Chốt phiên bản, lưu `pip freeze`, chạy clone sạch. |
| R2 | Archive không giữ lịch sử Git | Không thể review commit/đóng góp từ ZIP | Dùng fork thật để cung cấp SHA, PR, reviewer và issue. |
| R3 | Một số kết quả pilot cũ dễ bị nhầm với full-fold metrics | Rủi ro báo cáo sai | Tách rõ KT2 pilot và KT3 full-fold; dùng đúng artifacts đã chọn. |
| R4 | Nhãn Rhythm có phân bố đuôi dài; một số nhãn test có rất ít mẫu | Hạn chế dữ liệu/đánh giá | Báo cáo per-label support, F1, PR-AUC; không diễn giải quá mức. |
| R5 | Cờ Rhythm không mặc nhiên là chẩn đoán loạn nhịp | Rủi ro validity của nhãn | Mô tả đúng là selected rhythm statements; audit SCP mapping. |
| R6 | Chưa có external validation | Hạn chế generalizability | Nêu rõ trong kết luận; thiết kế đánh giá độc lập ở giai đoạn sau. |

### B3. Review nội bộ qua Pull Request trên fork

Trong hồ sơ hiện tại không có URL PR, comment review, reviewer khác tác giả hoặc commit sửa. Do đó, phần review PR chưa được chứng minh.

| PR | Tác giả | Reviewer | Nội dung review | Commit sửa | Trạng thái |
|---|---|---|---|---|---|
| Chưa có bằng chứng trong archive | — | — | — | — | Nhóm phải bổ sung link PR thật hoặc ghi rõ chưa thực hiện. |
| Chưa có bằng chứng trong archive | — | — | — | — | Nhóm phải bổ sung link PR thật hoặc ghi rõ chưa thực hiện. |

### B4. Biomedical Reproducibility Checklist

| Mục | Đánh giá hiện tại | Bằng chứng | Việc còn thiếu |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Một phần | PTB-XL/PhysioNet trong README | Ghi version, ngày tải, điều khoản, checksum. |
| Chia theo bệnh nhân + assert | Có mã, cần log | `src/data.py`, `src/models.py`, `check_patient_leakage.py` | Lưu stdout và trích file:dòng từ clone cuối. |
| Scaler/imputer/chọn đặc trưng chỉ fit trên Train | Một phần | Cấu hình preprocessing/RF | Xác minh toàn bộ bước fit trong pipeline cuối và trích file:dòng. |
| Cố định random seed | Một phần | Experiment metadata/cấu hình run | Ghi seed cho từng nhánh và các bước ngẫu nhiên. |
| requirements pin; README có lệnh tái lập | Chưa đầy đủ | `requirements.txt`, README | Lock dependency, clean-clone log. |
| Sensitivity, specificity, F1, ROC-AUC, PR-AUC + 95% CI | Một phần | Per-label metrics có nhiều chỉ số | Bổ sung sensitivity/specificity đầy đủ và CI có phương pháp rõ ràng; không tự suy diễn CI. |
| XAI + phân tích lỗi | Có module, bằng chứng kết quả chưa đầy đủ | `src/xai*.py` | Lưu kết quả XAI, ví dụ đúng/sai và đánh giá độ ổn định. |
| Số liệu truy vết tới output | Có cho hai run đã chọn | `metrics.json`, `per_label_metrics.csv`, `test_predictions.npz` | Lưu checksum và manifest artifacts. |
| Trích dẫn có trong `.bib`, DOI đã xác minh | Chưa xác minh đầy đủ trong repo | Danh mục tài liệu báo cáo nghiên cứu | Chạy kiểm tra DOI và đối chiếu `.bib`. |
| AI Disclosure + `docs/ai_disclosure_log.md` | Cần xác nhận | Báo cáo KT3 có khai báo sử dụng AI | Bổ sung log theo đúng công cụ nhóm thực tế đã dùng. |

### B5. Review lại y văn và phép so sánh

KT2 có phần tổng quan y văn và so sánh phương pháp. Trong bộ hồ sơ hiện tại chưa có ma trận KT1/KT2 đầy đủ kèm PDF gốc để lấy ngẫu nhiên ba số liệu và kiểm tra DOI bằng công cụ lớp. Vì vậy, nhóm không tạo bảng xác nhận kiểm chứng giả.

Khi hoàn thiện hồ sơ, cần:
1. Đặt ma trận KT1 và KT2 cạnh nhau, ghi rõ bài thêm/bỏ và lý do.
2. Chọn ngẫu nhiên ba số liệu, ghi seed/cách chọn, số trang hoặc bảng trong PDF gốc.
3. Chạy kiểm DOI `--online`, lưu kết quả.
4. Khi so sánh kết quả với y văn, ghi rõ khác biệt về dataset version, sampling rate, label mapping, split, cohort, threshold và metric. Không so sánh trực tiếp các chỉ số nếu protocol khác nhau.

---

## C. QUẢN LÝ DỰ ÁN

### C1. Kế hoạch so với thực tế

Timeline KT2 B4 nguyên bản và ngày hoàn thành theo từng thành viên chưa có trong bộ hồ sơ hiện tại. Bảng dưới đây ghi các đầu việc có thể xác định từ sản phẩm dự án; không tự đặt ngày dự kiến/ngày hoàn thành.

| Việc | Phụ trách | Mốc | Ngày dự kiến KT2 | Ngày xong thực tế | Bằng chứng/trạng thái |
|---|---|---|---|---|---|
| Xây dựng dữ liệu PTB-XL và mapping nhãn | Chưa xác minh theo alias | Data pipeline | Cần lấy KT2 B4 | Chưa xác minh | `src/data.py`; cần commit/issue. |
| Xây dựng preprocessing ECG | Chưa xác minh theo alias | Signal processing | Cần lấy KT2 B4 | Chưa xác minh | `src/signal.py`; cần commit/issue. |
| Xây dựng CNN Diagnostic | Chưa xác minh theo alias | Model development | Cần lấy KT2 B4 | Chưa xác minh | `src/models.py`; CNN full-fold artifacts. |
| Xây dựng RF Rhythm và feature extraction | Chưa xác minh theo alias | Model development | Cần lấy KT2 B4 | Chưa xác minh | `src/features.py`, `src/models.py`; RF full-fold artifacts. |
| Metrics, threshold, XAI | Chưa xác minh theo alias | Evaluation | Cần lấy KT2 B4 | Chưa xác minh | `src/metrics.py`, `src/xai*.py`; artifacts. |
| Tích hợp prototype nghiên cứu | Chưa xác minh theo alias | Integration | Cần lấy KT2 B4 | Chưa xác minh | `app.py`, README; giao diện Streamlit. |

### C2. Kỷ luật Git

ZIP source package không chứa thư mục `.git`, vì vậy không thể suy ra số liệu Git từ archive.

| Chỉ tiêu | Kết quả |
|---|---|
| Nhánh gd1–gd7 và SHA cuối | Chưa xác minh; cần lấy từ fork. |
| SHA nộp KT2 (40 ký tự) | Chưa có trong hồ sơ hiện tại. |
| Số issue báo cáo tuần/tổng số tuần | Chưa xác minh; cần GitHub Issues. |
| Tỷ lệ commit theo quy ước | Chưa xác minh; cần chạy lệnh trên clone có `.git`. |
| Commit theo thành viên | Chưa xác minh; cần `git shortlog -sn`, sau đó thay tên bằng alias. |
| SHA nộp KT3 | Điền sau khi commit bản cuối. |

Lệnh nhóm cần chạy trên clone thật:

```bash
git status --short
git branch -a
git log --oneline --decorate -20
git shortlog -sn
git log --pretty=format:%s
```

### C3. Vai trò và đóng góp theo CRediT

Không tự gán vai trò cho từng thành viên khi chưa có bảng đóng góp và commit/PR tương ứng. Nhóm cần xác nhận bảng dưới đây bằng alias/MSSV và bằng chứng.

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng |
|---|---|---|---|
| Conceptualization | [Nhóm xác nhận] | Câu hỏi nghiên cứu, phạm vi Diagnostic/Rhythm | KT1/KT2, issue hoặc commit |
| Data curation / Software | [Nhóm xác nhận] | Nạp dữ liệu, mapping nhãn, preprocessing, feature extraction | File và commit cụ thể |
| Methodology / Validation | [Nhóm xác nhận] | Patient-level split, CNN/RF, metrics, threshold | File, log và artifacts |
| Visualization / Writing | [Nhóm xác nhận] | XAI, giao diện nghiên cứu, báo cáo | File, commit hoặc PR |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro | Điều quan sát được | Cách xử lý/đánh giá hiện tại | Bằng chứng |
|---|---|---|---|
| Leakage theo bệnh nhân | Nhiều ECG có thể thuộc cùng một patient | Dùng fold chính thức và kiểm tra patient overlap; cần lưu log | `src/data.py`, `src/models.py`, `check_patient_leakage.py` |
| Mất cân bằng nhãn Rhythm | Một số nhãn test chỉ có 2–14 mẫu | Báo cáo support và per-label metrics; không diễn giải F1 bằng 0 như bằng chứng nhãn không tồn tại | `per_label_metrics.csv` của RF |
| Khác biệt giữa pilot và full-fold | KT2 dùng pilot 100 records; artifacts sau đó có full-fold | Tách hai loại kết quả và nêu đúng run | KT2 slides; hai thư mục artifacts |
| Môi trường khó tái lập | Chưa có clean-clone log và lock đầy đủ | Cần pin dependency và lưu môi trường | `requirements.txt`, README |
| Chưa external validation | Chưa có đánh giá trên dataset độc lập | Giới hạn kết luận ở PTB-XL | README, hồ sơ nghiên cứu |

**Các quyết định kỹ thuật chính có thể xác định từ thiết kế hiện tại:**

| Quyết định | Lý do | Bằng chứng |
|---|---|---|
| Tách Diagnostic và Rhythm thành hai nhiệm vụ | Bộ nhãn, đầu vào và mô hình khác nhau; tránh gộp các kết cục không đồng nhất | KT2; `src/data.py`; `src/models.py` |
| Dùng fold PTB-XL 1–8/9/10 theo patient | Giảm nguy cơ cùng bệnh nhân xuất hiện ở nhiều tập | `strat_fold`, `patient_id`; `src/data.py` |
| Chọn threshold trên Validation | Tránh điều chỉnh ngưỡng theo Test | `src/metrics.py`, `per_label_metrics.csv` |

Ngày ra quyết định, phương án thay thế và commit liên quan cần được bổ sung từ Git history; không suy ra ngày từ tên thư mục artifacts.

---

## D. QUẢN LÝ DỮ LIỆU NGHIÊN CỨU (RDM)

### D1. Dự án theo vòng đời dữ liệu 7 giai đoạn

| Giai đoạn | Thực hành của dự án | Bằng chứng hiện có | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch/DMP | Xác định PTB-XL, hai nhánh nhãn, pipeline và mục tiêu phân loại | KT2, README, mã nguồn | Chưa có DMP độc lập được phê duyệt, người Data Steward và lịch rà soát. |
| 2. Thu thập | Sử dụng PTB-XL và metadata WFDB/CSV | `ptbxl_database.csv`, README | Cần ghi phiên bản dataset, ngày tải, điều khoản, checksum và nơi lưu bản gốc. |
| 3. Xử lý/làm sạch | Parse SCP codes, lọc bản ghi theo target labels, đọc tín hiệu và kiểm tra cấu trúc | `src/data.py`, `src/signal.py` | Cần log số mẫu ở từng bước, số bản ghi lỗi và lý do loại. |
| 4. Chuẩn hóa | Lọc tín hiệu 0.5–45 Hz; xử lý theo sampling rate; tạo feature vector cho RF | `src/signal.py`, `src/features.py` | Cần ghi rõ đơn vị, lead order, phiên bản cấu hình và bước fit chỉ trên Train. |
| 5. Phân tích/tái lập | CNN, RF, threshold Validation, metrics theo nhãn, lưu predictions | Artifacts full-fold, `src/models.py`, `src/metrics.py` | Thiếu clean-clone log, dependency lock, checksum và CI cho mọi chỉ số. |
| 6. FAIR và chia sẻ | Chia sẻ mã nguồn và kết quả tổng hợp; dữ liệu nguồn không đưa vào repo | README, source package | Cần metadata mô tả, license cho mã/artifacts và quy trình truy cập dữ liệu gốc. |
| 7. Lưu trữ/hủy an toàn | Lưu code, artifacts và báo cáo trong kho dự án | Thư mục artifacts và hồ sơ nhóm | Chưa có retention schedule, backup policy và quy trình xóa được phê duyệt. |
| Quản trị dữ liệu | Cần thống nhất tên biến, phiên bản và nguồn dữ liệu | Các module dữ liệu | Chưa có Data Steward được chỉ định chính thức. |
| Bảo mật/riêng tư | Không đưa dữ liệu ECG nguồn vào repo công khai; hạn chế chia sẻ định danh | README và cấu trúc repo | Cần kiểm tra quyền truy cập thư mục dữ liệu và log. |
| Pháp lý/đạo đức | Sử dụng dataset theo điều khoản của PhysioNet/PTB-XL | Nguồn PTB-XL | Cần lưu bản điều khoản/license áp dụng tại thời điểm tải và xác nhận quyền chia sẻ artifacts. |
| Data Steward | Theo dõi phiên bản, checksum, dictionary và provenance | Chưa có phân công xác minh | Nhóm cần chỉ định một MSSV/alias và ghi lịch kiểm tra. |

### D2. Data Management Plan (DMP) rút gọn

**1. Loại dữ liệu**

| Nhóm dữ liệu | Định dạng | Nội dung | Quản lý |
|---|---|---|---|
| Dữ liệu nguồn | WFDB, CSV | ECG 12 chuyển đạo, metadata PTB-XL, SCP codes, `patient_id`, `strat_fold` | Lưu tại vị trí dữ liệu được cấp phép; không commit dữ liệu nguồn vào repo công khai. |
| Dữ liệu dẫn xuất | CSV/Parquet/NumPy | Bảng nhãn, tín hiệu sau lọc, feature matrix, prediction arrays | Gắn phiên bản pipeline và thông tin nguồn. |
| Mô hình | Checkpoint/pickle | CNN checkpoint, Random Forest estimator | Chỉ chia sẻ khi điều khoản và cấu hình cho phép; ghi rõ run ID. |
| Kết quả | JSON/CSV/PNG | Metrics tổng hợp, per-label metrics, thresholds, biểu đồ | Lưu cùng run ID, seed và metadata. |
| Tài liệu | MD/DOCX/PDF | README, protocol, DMP, data dictionary, báo cáo | Quản lý phiên bản trong kho nhóm. |

**2. Công cụ, phần mềm và mã nguồn**

Python là ngôn ngữ xử lý chính. Các thành phần phần mềm được xác định trong source package gồm NumPy, pandas, SciPy, WFDB, scikit-learn, PyTorch và Streamlit. Mã dự án được tổ chức trong `src/data.py`, `src/signal.py`, `src/features.py`, `src/models.py`, `src/metrics.py`, `src/predict.py`, các module `src/xai*.py` và `app.py`. Phiên bản chính xác của toàn bộ dependency tại thời điểm tạo artifacts cần được chốt bằng `pip freeze`/lock file; không dùng phiên bản suy đoán.

**3. Chuẩn dữ liệu**

- WFDB được dùng cho tín hiệu ECG; CSV dùng cho metadata và bảng đặc trưng; JSON/NPZ dùng cho metadata run và dự đoán.
- Mỗi bản ghi cần giữ `ecg_id`, `patient_id`, `strat_fold`, sampling rate, thứ tự chuyển đạo và mã nhãn.
- `patient_id` chỉ phục vụ nhóm bệnh nhân và chia tập, không được dùng làm biến dự báo.
- Chưa có bằng chứng dự án ánh xạ đầy đủ nhãn sang LOINC, SNOMED CT hoặc ICD-10. Không tuyên bố đã đạt liên thông chuẩn lâm sàng; đây là hạn chế khi tích hợp với hệ thống bệnh viện.

**4. Bảo tồn, kho lưu trữ và thời hạn**

Mã nguồn được quản lý trên repository của nhóm; dữ liệu gốc PTB-XL được lưu riêng theo điều khoản nguồn dữ liệu. Các artifacts và báo cáo được lưu theo run ID. Nhóm cần thống nhất nơi backup, người có quyền truy cập, thời hạn lưu sau học phần và cách xóa dữ liệu dẫn xuất khi hết thời hạn. Các thông tin về retention/backup chưa có bằng chứng phê duyệt nên được xem là việc cần hoàn thiện.

**5. Truy cập, tái sử dụng, quyền riêng tư**

Việc truy cập và tái sử dụng dữ liệu phải tuân theo điều khoản PTB-XL/PhysioNet tại thời điểm tải. Không commit bản ghi ECG nguồn, dữ liệu có hạn chế truy cập hoặc thông tin có khả năng nhận diện lên repository công khai. Chỉ chia sẻ mã nguồn, thông tin cấu hình và kết quả tổng hợp khi được phép. Mặc dù dataset nghiên cứu đã được khử định danh theo tài liệu nguồn, nhóm vẫn không tự kết luận rủi ro tái định danh bằng không; cần hạn chế ghép dữ liệu ngoài và không công bố các định danh bản ghi nếu không cần thiết.

**6. Giám sát thực hiện**

Data Steward cần được nhóm chỉ định bằng MSSV/alias. Người này theo dõi phiên bản dataset, checksum, data dictionary, quyền truy cập, log làm sạch và sự tương ứng giữa code–run–metrics. Kiểm tra được ghi qua issue/checklist trước mỗi mốc nộp. Tại thời điểm lập báo cáo, người phụ trách và lịch kiểm tra chưa được xác minh nên chưa ghi tên.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu hiện có | Đánh giá |
|---|---|---|
| Protocol | KT2, README và báo cáo dự án | Nội dung câu hỏi, dataset, nhãn, split và mô hình đã có nhưng cần gom thành một protocol có version. |
| DMP | Mục D2 của báo cáo này | Bản kế hoạch rút gọn; cần nhóm phê duyệt người phụ trách, retention và backup. |
| CRF/bảng biến | PTB-XL metadata và bảng nhãn/feature matrix | Chưa có CRF độc lập; data dictionary dưới đây mô tả các trường chính. |

| Tên biến | Định nghĩa | Kiểu | Đơn vị/miền | Có tại T0? | Nguồn | Vai trò |
|---|---|---|---|---|---|---|
| `ecg_id` | Mã bản ghi ECG | ID | Mã định danh | Có trong metadata | `ptbxl_database.csv` | Join/audit; không predictor |
| `patient_id` | Mã bệnh nhân | ID | Mã định danh | Có trong metadata | `ptbxl_database.csv` | Group split; không predictor |
| `strat_fold` | Fold chính thức | Integer | 1–10 | Có trong metadata | `ptbxl_database.csv` | Chia tập; không predictor |
| `scp_codes` | Mã SCP gắn với bản ghi | Dictionary | SCP code/score | Sau gán nhãn metadata | `ptbxl_database.csv` | Nguồn tạo outcome |
| `filename_lr` | Đường dẫn bản ghi tần số thấp | String | Relative path | Có | `ptbxl_database.csv` | Truy xuất tín hiệu |
| `filename_hr` | Đường dẫn bản ghi tần số cao | String | Relative path | Có | `ptbxl_database.csv` | Truy xuất tín hiệu |
| ECG leads I, II, III, aVR, aVL, aVF, V1–V6 | Tín hiệu điện thế theo thời gian | Array/float | Đơn vị theo WFDB header; cần xác minh trước khi quy đổi | Sau khi thu nhận ECG | WFDB records | Input Diagnostic |
| `sampling_rate` | Tần số lấy mẫu | Integer | 100/500 Hz theo cấu hình | Có trong header/config | WFDB/header | Metadata xử lý |
| `_labels` | Nhãn mục tiêu được ánh xạ | List/binary vector | 5 Diagnostic hoặc 12 Rhythm | Outcome, không phải predictor | `build_table()` | Target |
| Feature vector | Đặc trưng số trích từ ECG | Float vector | Theo feature schema; 111 features ở run RF được chọn | Sau xử lý ECG | `src/features.py` | Input Rhythm |

Từ điển này là bản mô tả các trường chính được xác định trong pipeline. Trước khi công bố như data dictionary đầy đủ, nhóm cần bổ sung toàn bộ tên 111 đặc trưng RF, định nghĩa, đơn vị/miền giá trị và tỷ lệ thiếu từ đúng feature schema của run.

### D4. Truy vết nguồn gốc dữ liệu (provenance)

**Luồng cohort Diagnostic:**

```text
PTB-XL ban đầu: 21,799 ECG / 18,869 bệnh nhân
        |
        | Lọc bản ghi có ít nhất một trong 5 nhãn mục tiêu
        v
Cohort Diagnostic: 21,388 ECG / 18,617 bệnh nhân
        |
        +-- Train: 17,084 ECG / 14,823 bệnh nhân (fold 1–8)
        +-- Validation: 2,146 ECG / 1,917 bệnh nhân (fold 9)
        +-- Test: 2,158 ECG / 1,877 bệnh nhân (fold 10)
```

**Luồng cohort Rhythm trong run được chọn:**

```text
Cohort Rhythm sau điều kiện lọc riêng của nhánh: 21,030 ECG
        |
        +-- Train: 16,832 ECG / 14,574 bệnh nhân (fold 1–8)
        +-- Validation: 2,100 ECG / 1,872 bệnh nhân (fold 9)
        +-- Test: 2,098 ECG / 1,823 bệnh nhân (fold 10)
```

Cỡ mẫu Rhythm không được thay bằng cỡ mẫu Diagnostic. Hai cohort được lấy từ hai lần chạy với tiêu chí đủ nhãn riêng; số bệnh nhân và ECG phải được đọc từ metadata của từng run.

| Quyết định xử lý | Số mẫu ảnh hưởng | Bằng chứng | Ghi chú |
|---|---:|---|---|
| Loại bản ghi không có nhãn Diagnostic mục tiêu | 411 ECG (21,799 → 21,388) | Cohort metadata/run | Chưa có bảng audit từng bản ghi bị loại trong báo cáo. |
| Tạo tập Rhythm | Khác cohort Diagnostic; run được chọn có tổng 21,030 ECG | Rhythm `experiment_metadata.json` | Cần lưu tiêu chí lọc nhãn và danh sách count đầy đủ. |
| Lọc tín hiệu lỗi/không đúng định dạng | Chưa tổng hợp số lượng | `src/signal.py`, `scripts/validate_ecg_batch.py` | Cần log số lỗi và số bản ghi bỏ qua. |

Checksum của dữ liệu nguồn và feature table chưa có trong artifacts được kiểm tra. Vì vậy, nhóm chưa thể xác nhận bất biến dữ liệu giữa KT2 và KT3. Trước khi nộp, tạo manifest chứa dataset release, ngày tải, file name, kích thước và SHA-256; không đưa dữ liệu nguồn bị hạn chế lên repo công khai.

### D5. Lỗi thượng nguồn và bài học

**Rủi ro thượng nguồn được ưu tiên:** nhầm lẫn giữa cờ Rhythm trong SCP metadata và một chẩn đoán loạn nhịp đã được xác nhận. Nếu định nghĩa nhãn không rõ từ giai đoạn lập kế hoạch/thu thập, mô hình có thể học đúng nhãn metadata nhưng kết luận lâm sàng bị diễn giải sai. README đã cảnh báo `rhythm==1` không tự động đồng nghĩa với bệnh lý arrhythmia.

- Giai đoạn gốc: định nghĩa outcome và mapping nhãn.
- Ảnh hưởng: làm giảm validity của diễn giải lâm sàng, đặc biệt khi trình bày kết quả Rhythm.
- Biện pháp hiện tại: mô tả kết quả là phân loại các selected rhythm statements; không tuyên bố mô hình chẩn đoán loạn nhịp.
- Bằng chứng: README, `src/data.py`, `scp_statements.csv`.
- Chi phí sửa thực tế (giờ công/commit/kết quả thay đổi): chưa có Git history và issue log để định lượng.

Bài học là định nghĩa outcome và từ điển nhãn phải được phê duyệt trước khi huấn luyện. Không thể sửa một định nghĩa outcome chưa rõ chỉ bằng cách tăng độ phức tạp của mô hình.

---

## E. TỔNG HỢP VÀ TỰ THẨM ĐỊNH

### E1. Chuỗi lập luận từ câu hỏi đến kết quả

| Câu hỏi nghiên cứu | Khoảng trống | Phương pháp | Kết quả đã kiểm tra | Hạn chế |
|---|---|---|---|---|
| Có thể phân loại đồng thời nhiều nhóm chẩn đoán ECG không? | Các bất thường có thể đồng xuất hiện; bài toán không phù hợp ép về một lớp duy nhất | 1D CNN trên tín hiệu 12 chuyển đạo, 5 đầu ra sigmoid | Diagnostic full-fold: Macro-F1 0.7417; Micro-F1 0.7706; Macro-AUROC 0.9202; Macro-AUPRC 0.8069; Hamming Loss 0.1239 | Không có external validation; cần CI và đánh giá độc lập. |
| Có thể phân loại các rhythm statements đã chọn không? | Nhãn không đồng đều và đuôi dài | Random Forest trên 111 đặc trưng; bộ phân loại theo từng nhãn | Rhythm full-fold: Macro-F1 0.3976; Micro-F1 0.8626; Macro-AUROC 0.8854; Macro-AUPRC 0.4158; Hamming Loss 0.0237 | Macro-F1 thấp; bốn nhãn rất hiếm có F1 = 0. Không khẳng định chẩn đoán loạn nhịp lâm sàng. |
| Mô hình có thể tổng quát hóa ngoài PTB-XL không? | Chưa có đánh giá độc lập | Chưa thực hiện external validation | Chưa có kết quả để kết luận | Cần dataset độc lập và protocol kiểm định trước khi kết luận. |

**Kết quả Diagnostic CNN theo từng nhãn:**

| Nhãn | Support | Precision | Recall | F1 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| NORM | 963 | 0.8073 | 0.8962 | 0.8494 | 0.9378 | 0.9125 |
| MI | 550 | 0.6987 | 0.7673 | 0.7314 | 0.9179 | 0.8085 |
| STTC | 521 | 0.7066 | 0.8369 | 0.7663 | 0.9359 | 0.8232 |
| CD | 496 | 0.7973 | 0.7056 | 0.7487 | 0.9092 | 0.8234 |
| HYP | 262 | 0.5686 | 0.6641 | 0.6127 | 0.9000 | 0.6670 |

**Rhythm RF: các nhãn thể hiện rõ vấn đề mất cân bằng**

| Nhãn | Support | Precision | Recall | F1 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| SR | 1,674 | 0.9056 | 0.9630 | 0.9334 | 0.9211 | 0.9732 |
| AFIB | 152 | 0.5798 | 0.7171 | 0.6412 | 0.9583 | 0.6453 |
| STACH | 82 | 0.7766 | 0.8902 | 0.8295 | 0.9942 | 0.9034 |
| SARRH | 77 | 0.3243 | 0.3117 | 0.3179 | 0.9209 | 0.2942 |
| SBRAD | 64 | 0.6735 | 0.5156 | 0.5841 | 0.9421 | 0.6297 |
| PACE | 28 | 0.5667 | 0.6071 | 0.5862 | 0.9203 | 0.6002 |
| SVARR | 14 | 0.0000 | 0.0000 | 0.0000 | 0.6106 | 0.0158 |
| BIGU | 8 | 0.3000 | 0.3750 | 0.3333 | 0.8149 | 0.1495 |
| AFLT | 7 | 0.7500 | 0.4286 | 0.5455 | 0.8737 | 0.5334 |
| SVTAC | 3 | 0.0000 | 0.0000 | 0.0000 | 0.9901 | 0.0852 |
| PSVT | 2 | 0.0000 | 0.0000 | 0.0000 | 0.7234 | 0.1005 |
| TRIGU | 2 | 0.0000 | 0.0000 | 0.0000 | 0.9556 | 0.0599 |

Các chỉ số tổng hợp:

| Chỉ số | Diagnostic CNN | Rhythm RF |
|---|---:|---:|
| Macro-F1 | 0.7417 | 0.3976 |
| Micro-F1 | 0.7706 | 0.8626 |
| Macro Precision | 0.7157 | 0.4064 |
| Macro Recall | 0.7740 | 0.4007 |
| Macro-AUROC | 0.9202 | 0.8854 |
| Macro-AUPRC | 0.8069 | 0.4158 |
| Hamming Loss | 0.1239 | 0.0237 |

Các số liệu được đối chiếu với `metrics.json`, `per_label_metrics.csv` và dự đoán trong `test_predictions.npz` của hai run đã nêu ở A3. Chưa có 95% confidence interval được tính và lưu cho hai kết quả full-fold này; do đó báo cáo không tự thêm CI. Cần bổ sung bootstrap CI với đơn vị lấy mẫu là bệnh nhân nếu nhóm thực hiện được quy trình đúng và lưu script/output.

**Diễn giải:** Micro-F1 của Rhythm cao hơn Macro-F1 đáng kể vì nhãn SR có support lớn và F1 cao, trong khi các nhãn hiếm đóng góp ít mẫu nhưng vẫn được tính trọng số ngang nhau trong Macro-F1. Bốn nhãn SVARR, SVTAC, PSVT và TRIGU có support lần lượt 14, 3, 2 và 2; F1 bằng 0 ở test. Kết quả này cho thấy mô hình chưa học được khả năng nhận diện đáng tin cậy các nhãn rất hiếm. AUROC cao ở một nhãn không đồng nghĩa threshold hiện tại cho F1 tốt; với số dương tính rất nhỏ, các ước lượng cũng biến động mạnh.

**Kết luận đối với câu hỏi nghiên cứu:** nhóm đã xây dựng và đánh giá được hai nhánh phân loại đa nhãn trên PTB-XL với kết quả full-fold có thể truy xuất. Diagnostic CNN cho kết quả cân bằng hơn giữa các nhãn. Rhythm RF đạt Micro-F1 cao nhưng Macro-F1 thấp và hiệu năng nhãn hiếm yếu. Vì chưa có external validation, CI đầy đủ và xác nhận clean-clone, kết quả chỉ hỗ trợ kết luận trong phạm vi các cohort PTB-XL và cấu hình đã thử nghiệm; chưa đủ cơ sở cho ứng dụng lâm sàng.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở giai đoạn trước/KT2 | Đánh giá hiện nay | Lý do | Bằng chứng/khoảng trống |
|---|---|---|---|---|
| Participants and data | Nguy cơ selection/generalizability | Trung bình, còn hạn chế | PTB-XL có patient-level folds; chưa có external validation; cohort Rhythm khác Diagnostic | `patient_id`, `strat_fold`, experiment metadata; cần audit tiêu chí lọc và dataset version. |
| Predictors | Nguy cơ preprocessing/feature leakage | Một phần được kiểm soát | Có pipeline xử lý tín hiệu và feature extraction; cần xác minh mọi bước fit trên Train | `src/signal.py`, `src/features.py`, `src/models.py`; cần file:dòng và log. |
| Outcome | Nguy cơ mapping/ý nghĩa nhãn | Đáng chú ý, đặc biệt với Rhythm | Mapping dựa SCP statements; cờ Rhythm không tự động là chẩn đoán bệnh lý | `src/data.py`, `scp_statements.csv`, README. |
| Analysis | Nguy cơ mất cân bằng, threshold, uncertainty và reproducibility | Trung bình–cao | Có per-label metrics và threshold Validation-only; nhãn hiếm yếu, chưa có CI full-fold và clean-clone evidence | Artifacts hai run; thiếu CI và external test. |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Có thể xử lý trước Final? |
|---|---|---|---|---|
| 1 | Chưa có clean-clone log, dependency lock và manifest checksum gắn với artifacts | Archive không có `.git`; thiếu log môi trường/runtime/checksum | Chưa chứng minh được toàn bộ kết quả tái lập từ đầu đến cuối | Có thể cải thiện bằng clone sạch, lock dependencies và lưu logs. |
| 2 | Rhythm mất cân bằng mạnh; bốn nhãn hiếm có F1 = 0 | Support SVARR 14, SVTAC 3, PSVT 2, TRIGU 2; F1 = 0 | Không thể tuyên bố mô hình nhận diện tốt toàn bộ 12 nhãn | Có thể cải thiện báo cáo, audit mapping và đánh giá thêm; không thể khắc phục thiếu mẫu chỉ bằng diễn giải. |
| 3 | Chưa có external validation và CI đầy đủ cho full-fold metrics | Không có bộ dữ liệu độc lập/CI đã lưu trong artifacts được kiểm tra | Chưa chứng minh khả năng tổng quát hóa hoặc độ bất định của ước lượng | Cần nghiên cứu bổ sung; phải nêu rõ giới hạn trong bản nộp hiện tại. |

---

## F. KHAI BÁO SỬ DỤNG AI

| Công cụ | Phần việc được hỗ trợ | Cách nhóm kiểm chứng |
|---|---|---|
| ChatGPT | Hỗ trợ cấu trúc báo cáo, rà soát rubric, diễn đạt và kiểm tra tính nhất quán giữa các phần | Đối chiếu nội dung với đề cương KT3, KT2, mã nguồn và artifacts; số liệu metrics được đối chiếu từ các file kết quả. |
| Công cụ AI khác | Nhóm xác nhận: [ghi tên công cụ hoặc “Không sử dụng”] | [Ghi phần việc và cách kiểm chứng tương ứng.] |

AI không được dùng để tạo số liệu thực nghiệm, commit SHA, PR, review comments, người phụ trách hoặc kết quả kiểm thử chưa tồn tại. Nhóm chịu trách nhiệm cuối cùng về tính chính xác của báo cáo và mọi nội dung được nộp.

---

## DANH MỤC BẰNG CHỨNG ĐÃ SỬ DỤNG

1. Đề cương Bài kiểm tra lần 3 – `kiem_tra_lan_3.md.docx`.
2. Bài trình bày KT2 – `ECG_Project_Report(3).pptx`.
3. Source package – `ECG-Research-Platform-Full.zip`, gồm README, `requirements.txt`, `app.py`, các module `src/` và scripts kiểm tra.
4. Diagnostic CNN run – `artifacts/cnn1d_20261208_120446_86d9ed/`.
5. Rhythm RF run – `artifacts/random_forest_20261208_142040_a4432b/`.
6. Các file kết quả: `metrics.json`, `experiment_metadata.json`, `per_label_metrics.csv`, `test_predictions.npz`.

## DANH SÁCH VIỆC PHẢI CHỐT TRƯỚC KHI COMMIT/NỘP

| Ưu tiên | Việc cần hoàn tất | Bằng chứng phải lưu |
|---|---|---|
| Bắt buộc | Bổ sung bản KT1 gốc hoặc xác nhận chính thức không có bản nộp KT1 trong hồ sơ nhóm | KT1 PDF/link; đối chiếu từng cam kết |
| Bắt buộc | Điền fork URL, nhánh, SHA KT2 và thành viên/alias theo vai trò | GitHub fork; SHA 40 ký tự |
| Bắt buộc | Chạy `validate_submission.py` và `review_project.py --online` đúng lệnh của học phần | Output, ngày chạy, SHA được review, bảng xử lý finding |
| Bắt buộc | Bổ sung ít nhất 2 PR nội bộ theo rubric nếu nhóm đã thực hiện; nếu chưa, cần hoàn thành review thật | Link PR, reviewer khác tác giả, comment và commit sửa |
| Bắt buộc | Đối chiếu timeline KT2 B4 và nhật ký Git | Ngày dự kiến/thực tế, issue, commit, `git shortlog -sn` |
| Bắt buộc | Chốt Data Steward, retention, backup và dataset checksum | Alias, DMP đã phê duyệt, manifest SHA-256 |
| Nên làm | Chạy clean-clone và lưu environment freeze/runtime | Log đầy đủ, Python/dependency versions, hardware |
| Nên làm | Bổ sung 95% CI và feature dictionary đủ 111 đặc trưng | Script bootstrap theo patient, CI output, schema |
| Nên làm | Hoàn thiện `.bib`, DOI check và kiểm chứng 3 số liệu y văn | `.bib`, output DOI checker, trang/bảng PDF gốc |
| Sau học phần | External validation và kiểm tra độ ổn định/XAI | Dataset độc lập, protocol, kết quả và báo cáo |

---

**Kết luận chung:** Nhóm đã có hai pipeline phân loại riêng, các artifacts full-fold cho Diagnostic và Rhythm, cùng các chỉ số đánh giá theo nhãn có thể truy xuất. Kết quả Diagnostic CNN tốt hơn về tính cân bằng giữa các nhãn so với Rhythm RF. Tuy nhiên, hiệu năng của các nhãn Rhythm hiếm còn yếu; tính tái lập từ clone sạch, quy trình review theo công cụ lớp, hồ sơ Git/PR và một số thành phần DMP vẫn cần được hoàn thiện. Nhóm vì vậy giới hạn kết luận ở mức nghiên cứu trên PTB-XL, không xem đây là hệ thống chẩn đoán lâm sàng.
