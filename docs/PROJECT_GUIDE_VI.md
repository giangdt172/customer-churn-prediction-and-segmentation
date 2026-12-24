# Cẩm nang hiểu sâu Project: Customer Churn Prediction & Segmentation (Digital Bank)

Tài liệu này giúp bạn **hiểu tận gốc từ bài toán kinh doanh → từng biến dữ liệu → cách sinh dữ liệu giả lập → làm sạch & tạo đặc trưng → huấn luyện & giải thích mô hình → cách chọn & đặt tên cụm (cluster) → cách ra quyết định giữ chân từng nhóm khách hàng → triển khai & giám sát**. Mọi con số đều lấy trực tiếp từ kết quả đã chạy và kiểm chứng trong thư mục [`reports/`](../reports/), kèm link tới đúng file và dòng code.

---

## Mục lục

1. [Aim, Scope & Luồng tổng thể của Project](#1-aim-scope--luồng-tổng-thể-của-project)
2. [Dữ liệu gốc & Module 1 — Bộ sinh dữ liệu hành vi giả lập (Label-Free)](#2-dữ-liệu-gốc--module-1--bộ-sinh-dữ-liệu-hành-vi-giả-lập-label-free)
3. [Module 3 — Làm sạch dữ liệu & Quy tắc cách ly (Quarantine)](#3-module-3--làm-sạch-dữ-liệu--quy-tắc-cách-ly-quarantine)
4. [Module 4 — Feature Engineering & Chia 4 tập chống rò rỉ dữ liệu](#4-module-4--feature-engineering--chia-4-tập-chống-rò-rỉ-dữ-liệu)
5. [Module 2 — EDA thuần tập Train & 3 phát hiện kinh doanh cốt lõi](#5-module-2--eda-thuần-tập-train--3-phát-hiện-kinh-doanh-cốt-lõi)
6. [Module 5A — Classification, Calibration, Explainability, Lift & Fairness](#6-module-5a--classification-calibration-explainability-lift--fairness)
7. [Module 5B — Clustering: Chọn `k` thế nào & Đặt tên cụm ra sao?](#7-module-5b--clustering-chọn-k-thế-nào--đặt-tên-cụm-ra-sao)
8. [Quyết định giữ chân khách hàng: Làm gì với từng nhóm & Tối ưu ngân sách](#8-quyết-định-giữ-chân-khách-hàng-làm-gì-với-từng-nhóm--tối-ưu-ngân-sách)
9. [Module 6 — Triển khai FastAPI v2.1 & Streamlit Workbench 6 trang](#9-module-6--triển-khai-fastapi-v21--streamlit-workbench-6-trang)
10. [Module 7 — Giám sát mô hình 4 trụ & Chính sách Retraining](#10-module-7--giám-sát-mô-hình-4-trụ--chính-sách-retraining)
11. [Module 8 — Tái lập, Notebooks, Kiểm thử & Split phụ](#11-module-8--tái-lập-notebooks-kiểm-thử--split-phụ)
12. [Bộ câu hỏi vấn đáp khó nhất & Cách trả lời chắc điểm](#12-bộ-câu-hỏi-vấn-đáp-khó-nhất--cách-trả-lời-chắc-điểm)

---

## 1. Aim, Scope & Luồng tổng thể của Project

### 1.1. Bài toán kinh doanh (Aim)

Project đóng vai đội phân tích dữ liệu (Analytics Team) của một ngân hàng số, trả lời **4 câu hỏi liên tiếp** thay vì chỉ dừng ở "dự đoán đúng bao nhiêu phần trăm":

1. **Ai có nguy cơ rời bỏ (churn)?** → Nhánh **Classification (Module 5A)** ước lượng xác suất rủi ro đã hiệu chỉnh (calibrated probability) cho từng khách hàng.
2. **Tại sao khách hàng đó có nguy cơ rời bỏ?** → **Explainability (TreeSHAP)** chỉ ra đúng 3 yếu tố kéo rủi ro tăng/giảm của từng người.
3. **Khách hàng đó thuộc nhóm hành vi nào?** → Nhánh **Segmentation (Module 5B)** gom khách hàng thành các persona dễ hiểu để chọn *cách tiếp cận phù hợp*.
4. **Với ngân sách có hạn, nên liên hệ ai trước và làm gì?** → Tầng **Decision Policy** ghép ma trận **Risk × Persona** với **CLV proxy** và bài toán tối ưu ngân sách (Budget Frontier).

### 1.2. Phạm vi (Scope): Project *có* khẳng định gì và *không* khẳng định gì?

> [!IMPORTANT]
> Trong môn Business Analytics, sự trung thực về giới hạn dữ liệu giúp bạn **ăn điểm phương pháp** và không bị giảng viên bắt bẻ khi bảo vệ.

| Project **CÓ** làm và chứng minh | Project **KHÔNG** tuyên bố quá mức |
|---|---|
| Dự đoán nhãn `churn` gốc trên 10,000 hồ sơ Kaggle với kỷ luật chống rò rỉ dữ liệu nghiêm ngặt | **Không** có timestamp thật, nên không khẳng định nhãn gốc là churn của quý tới thực tế |
| Mô phỏng 12 tháng hành vi **không dùng nhãn churn** (label-free), đạt 7/7 kiểm tra kế toán/logic | **Không** khẳng định dữ liệu giả lập là log ngân hàng thật hay tự tạo ra thêm bằng chứng độc lập về churn |
| Đo hiệu năng kinh tế theo kịch bản giả định (`V`, `q`, `C`, `budget`) và `clv_proxy` minh họa | **Không** khẳng định đây là lợi nhuận thực tế (P&L) hay hiệu quả nhân quả (cần A/B test ngoài đời) |
| Kiểm tra công bằng (Fairness Audit), giám sát 4 trụ qua replay & 2 kịch bản stress shift | **Không** có dòng sự kiện giao dịch thời gian thực (real-time production stream) hay tự động retrain |

### 1.3. Luồng thực thi tổng thể (tại sao Module 2 lại chạy *sau* Module 4?)

Pipeline đầy đủ chạy qua [`run_all.py`](../run_all.py#L22-L136) trong khoảng **~28.5 giây**. Thứ tự chạy được thiết kế cố ý để **triệt tiêu data leakage**:

```mermaid
flowchart LR
    M1["Module 1<br/>Sinh 120k dòng hành vi<br/>(Label-Free)"] --> M3["Module 3<br/>Làm sạch & Quarantine"]
    M3 --> M4["Module 4<br/>Feature Eng & Chia 4 tập<br/>60 / 10 / 15 / 15"]
    M4 --> M2["Module 2<br/>EDA CHỈ TRÊN TRAIN<br/>(n = 6,000)"]
    M4 --> M5A["Module 5A<br/>18 models + Platt Cal<br/>Chọn theo Validation F1"]
    M4 --> M5B["Module 5B<br/>K-Means + Ward + A/B/C/D<br/>4 Personas (Label-Free)"]
    M5A --> FR["FREEZE<br/>Khóa SHA-256 hash"]
    M5B --> FR
    FR --> EVAL["Test duy nhất 1 lần<br/>SHAP · Lift · Fairness<br/>Risk × Persona · CLV Policy"]
    EVAL --> M6["Module 6<br/>FastAPI v2.1 +<br/>Streamlit 6 trang"]
    EVAL --> M7["Module 7<br/>Monitoring 4 trụ<br/>3 replay + 2 stress shift"]
    EVAL --> M8["Module 8<br/>PDF 13 trang · PPTX 13 slide<br/>4 Notebooks đã chạy"]
```

**Vì sao phải chia tập (Module 4) trước rồi mới làm EDA (Module 2)?**
Nếu làm EDA trên cả 10,000 khách hàng, mọi nhận xét/giả thuyết chọn biến của bạn đã "vô tình nhìn thấy" cả tập test. Chạy EDA sau khi tách tập đảm bảo **toàn bộ thống kê, biểu đồ Value-at-Risk và heatmaps chỉ đọc 6,000 dòng `train`**.

---

## 2. Dữ liệu gốc & Module 1 — Bộ sinh dữ liệu hành vi giả lập (Label-Free)

### 2.1. Dữ liệu gốc Kaggle (`data/raw/bank_customer_churn.csv`)

Có **10,000 khách hàng** duy nhất, **12 cột** (đọc và kiểm tra schema tại [`src/common.py`](../src/common.py#L18-L35)):

| Tên cột | Kiểu | Miền hợp lệ | Ý nghĩa kinh doanh |
|---|---|---|---|
| `customer_id` | int | dương, duy nhất | Mã định danh dùng để nối bảng — **không bao giờ đưa vào mô hình** |
| `credit_score` | int | 300–850 | Điểm tín dụng |
| `age` | int | 18–100 | Tuổi khách hàng |
| `tenure` | int | 0–10 | Số năm gắn bó với ngân hàng |
| `balance` | float | ≥ 0 | Số dư tiền gửi tại thời điểm chụp ảnh dữ liệu |
| `products_number` | int | 1–4 | Số sản phẩm ngân hàng đang nắm giữ |
| `credit_card` | 0/1 | {0, 1} | Có sở hữu thẻ tín dụng hay không |
| `active_member` | 0/1 | {0, 1} | Trạng thái thành viên hoạt động |
| `estimated_salary` | float | ≥ 0 | Thu nhập ước tính |
| `country` | chuỗi | France, Germany, Spain | Thị trường / quốc gia |
| `gender` | chuỗi | Female, Male | Giới tính (cần kiểm tra công bằng ở Module 5A) |
| `churn` | 0/1 | {0, 1} | **Nhãn mục tiêu** (2,037 người rời bỏ = **20.37%**, 7,963 người ở lại = **79.63%**) |

### 2.2. Tại sao cần sinh dữ liệu hành vi theo tháng & nguyên tắc `ALLOWLIST`

Đề bài yêu cầu kết hợp bảng hồ sơ Kaggle (tĩnh) với dữ liệu hành vi/giao dịch theo thời gian. Code sinh dữ liệu nằm ở [`src/business_understanding_data_generation/run.py`](../src/business_understanding_data_generation/run.py#L39-L194).

**Quy tắc sống còn — `ALLOWLIST` ([dòng 25](../src/business_understanding_data_generation/run.py#L25)):**
Bộ sinh **chỉ được phép đọc đúng 5 cột**:
`customer_id`, `active_member`, `products_number`, `balance`, `estimated_salary`.
- Cấm tuyệt đối `churn`, `country`, `gender`.
- Có test tự động `test_label_flip` ([`tests/test_validity.py`](../tests/test_validity.py#L24-L30)): đảo ngược toàn bộ nhãn `churn` thành `1 - churn` → dữ liệu sinh ra **giống hệt nhau từng ô một**. Điều này chứng minh không hề "gian lận" nhét đáp án vào dữ liệu giả lập.

### 2.3. Logic toán học bên trong bộ sinh 12 tháng (`month = -11 .. 0`)

Với mỗi khách hàng, bộ sinh khởi tạo 6 biến ẩn (latent variables) tại [dòng 56–77](../src/business_understanding_data_generation/run.py#L56-L77):
- `engagement_base`: mức gắn kết nền = `clip(0.22 + 0.31*active + 0.06*products + N(0, 0.16), 0.03, 0.97)` — người active và dùng nhiều sản phẩm có xu hướng tương tác cao hơn.
- `digital_affinity`: độ ưa chuộng kênh số ~ `Beta(3, 2)` (nghiêng về kênh mobile).
- `finance`: cường độ tài chính dựa trên `active` và `log(balance)`.
- `friction`: mức gặp trục trặc dịch vụ nền ~ `Beta(1.5, 8)` (đa số khách ổn định, một nhóm nhỏ hay gặp lỗi).
- `slope`: xu hướng dài hạn theo tháng ~ `N(0, 0.025)`.
- `typical_ticket`: giá trị giao dịch trung bình điển hình gắn với `estimated_salary`.

Sau đó lặp qua 12 kỳ 30 ngày (`-11` là xa nhất, `0` là tháng gần nhất). Ở mỗi tháng có thêm **tính mùa vụ** (`season`), **nhiễu tự tương quan** (`noise`), và **cú sốc đột ngột** (`shock` xảy ra với xác suất `5%/tháng` — cú sốc âm làm tăng `friction`).

**Toàn bộ 14 cột hành vi sinh ra mỗi tháng (10,000 × 12 = 120,000 dòng):**

| Cột | Phân phối / Công thức | Ý nghĩa nghiệp vụ & ràng buộc |
|---|---|---|
| `txn_count` | Negative Binomial, mean `(2 + 55*state*finance)*season` | Số giao dịch/tháng (cho phép độ phân tán cao như ngân hàng thật) |
| `txn_value` | `txn_count * typical_ticket * LogNormal(0, 0.28)` | Tổng giá trị giao dịch (= 0 khi `txn_count = 0`) |
| `app_logins` | Negative Binomial, mean `1 + 40*state*digital_affinity` | Số lần đăng nhập app thành công |
| `failed_logins` | `Binomial(app_logins + 2, clip(0.02 + 0.18*friction))` | Số lần đăng nhập lỗi (sai mật khẩu, lỗi xác thực) |
| `failed_transactions` | `Binomial(txn_count, clip(0.006 + 0.07*friction))` | Giao dịch lỗi (`<= txn_count`) |
| `complaints` | `Poisson(0.03 + 0.65*friction + 0.08*failed_txns)` | Số khiếu nại (tăng khi gặp lỗi giao dịch/ma sát) |
| `unresolved_complaints` | `Binomial(complaints, clip(0.10 + 0.45*friction))` | Khiếu nại chưa giải quyết (`<= complaints`) |
| `support_calls` | `complaints + Poisson(0.12 + 0.50*friction)` | Cuộc gọi CSKH (`>= complaints`) |
| `auto_debit_txns` | `Binomial(txn_count, clip(0.12 + 0.08*products))` | Giao dịch trích nợ tự động (đại diện độ "dính" sản phẩm, `<= txn_count`) |
| `mobile_txns`, `atm_txns`, `branch_txns` | Phân bổ nhị thức theo `channels` biến thiên theo tháng | Kênh giao dịch, **luôn cộng khớp tuyệt đối `txn_count`** |
| `monthly_balance` | Hồi quy trung bình quanh `balance` gốc, chặn `>= 0` | Số dư cuối mỗi tháng |
| `last_txn_day` | `ceil(30 * U^(1/txn_count))` nếu `txn_count > 0`, else `0` | Ngày giao dịch gần nhất trong tháng (1–30) |

### 2.4. Realism Audit & Business KPIs ban đầu

Hàm [`build_realism_audit()`](../src/business_understanding_data_generation/run.py#L197-L258) kiểm tra **7 đẳng thức kế toán** → lưu tại [`reports/week01/realism_checks.json`](../reports/week01/realism_checks.json) (7/7 đều `true`):
- Nhóm `active_member = 1` có trung bình **22.77** giao dịch & **15.66** login/tháng; nhóm `active_member = 0` chỉ có **9.33** giao dịch & **8.93** login/tháng.
- **KPIs kinh doanh** ([`reports/week01/summary.json`](../reports/week01/summary.json)):
  - Churn rate: **20.37%** (`Retention = 79.63%`)
  - Tổng tiền gửi toàn ngân hàng: **764.86M**
  - **Balance-at-Risk** (tổng tiền gửi của nhóm churn): **185.59M (chiếm 24.26% tổng tiền gửi!)** → khách hàng rời bỏ *giàu hơn trung bình*.
  - `clv_proxy` trung bình **990.4**, trung vị **1,094.9** đơn vị/năm (xem công thức tại mục 8.2).

---

## 3. Module 3 — Làm sạch dữ liệu & Quy tắc cách ly (Quarantine)

Code nằm ở [`src/data_cleaning/run.py`](../src/data_cleaning/run.py). Tư duy chuẩn của BA là **phân biệt dữ liệu *sai hỏng* với dữ liệu *hiếm nhưng hợp lệ***:

1. **Cách ly dòng (`quarantine`)** khi sai định danh hoặc nhãn ([`clean_customers`, dòng 28–82](../src/data_cleaning/run.py#L28-L82)):
   - `customer_id` bị thiếu, âm, không nguyên, hoặc trùng mâu thuẫn; hoặc `churn` không thuộc `{0, 1}` → tách ra file `customers_quarantine.csv` để kiểm tra tay.
2. **Đánh dấu thành `NaN` thay vì xóa dòng** khi biến đầu vào ngoài miền hợp lệ (`age` ngoài 18–100, `balance < 0`, `credit_score` ngoài 300–850...):
   - Tại sao? Để giữ nguyên khách hàng đó và giao việc điền giá trị thiếu (median/mode) cho pipeline **fit riêng trên tập `train`**, tránh mất mẫu oan và tránh rò rỉ thống kê.
3. **Không xóa mù ngoại lai IQR & giữ nguyên `balance = 0`:**
   - Có **3,617 / 10,000** tài khoản có số dư đúng bằng 0. Đây là trạng thái ngân hàng thật (chủ yếu là khách Pháp/Tây Ban Nha dùng 2 sản phẩm — xem mục 5). Xóa chúng sẽ làm méo hoàn toàn phân bố dữ liệu!
4. **Kiểm tra chéo bảng hành vi (`clean_behavior`)** ([dòng 85–125](../src/data_cleaning/run.py#L85-L125)): xác thực đủ 7 đẳng thức kế toán trên cả 120,000 dòng (0 dòng bị cách ly — xem [`reports/week03/before_after.json`](../reports/week03/before_after.json)).

---

## 4. Module 4 — Feature Engineering & Chia 4 tập chống rò rỉ dữ liệu

Code nằm ở [`src/feature_engineering/features.py`](../src/feature_engineering/features.py) và [`src/feature_engineering/run.py`](../src/feature_engineering/run.py).

### 4.1. Chia 4 tập phân tầng (`seed = 2027`)

Lưu tại `artifacts/splits.csv`, giữ nguyên tỷ lệ churn **~20.4%** ở cả 4 tập:

| Tập | Số dòng | Tỷ lệ | Vai trò duy nhất (nghiêm ngặt) |
|---|---:|---:|---|
| **`train`** | 6,000 | 60% | EDA, fit imputer/scaler/encoder, chọn biến MI, train model, fit cụm & đặt tên persona |
| **`calibration`** | 1,000 | 10% | **Chỉ** để fit Platt scaling biến điểm thô thành xác suất chuẩn |
| **`validation`** | 1,500 | 15% | Chọn ngưỡng F1/recall/value, chọn model thắng, chọn `k` cụm |
| **`test`** | 1,500 | 15% | Khóa kín cho đến bước cuối — đánh giá công bằng duy nhất 1 lần |

### 4.2. Hai nhóm đặc trưng được tạo ra

#### (a) 5 tỷ số ngân hàng gốc — `STATIC_DOMAIN` ([`features.py`, dòng 18–36](../src/feature_engineering/features.py#L18-L36))
Tính thuần **từng dòng** từ dữ liệu gốc (không cần lịch sử tháng giả lập, nên dùng được ngay cho khách hàng mới ở `POST /predict`):

| Feature | Công thức | Ý nghĩa nghiệp vụ |
|---|---|---|
| `balance_to_salary_ratio` | `balance / (max(estimated_salary, 0) + 1)` | Mức độ tập trung tài sản tại ngân hàng so với thu nhập |
| `balance_per_product` | `balance / max(products_number, 1)` | Độ sâu số dư bình quân trên mỗi sản phẩm |
| `is_zero_balance_static` | `1` nếu `balance == 0`, ngược lại `0` | Tách biệt rõ nhóm không để tiền gửi (hurdle indicator) |
| `tenure_to_age_ratio` | `tenure / max(age, 18)` | Tỷ trọng cuộc đời khách gắn bó với ngân hàng |
| `is_high_product_count` | `1` nếu `products_number >= 3`, ngược lại `0` | Bắt trực tiếp điểm gãy phi tuyến ở nhóm 3–4 sản phẩm |

> **Hiệu quả thực tế:** Chỉ riêng 5 tỷ số này đã đẩy **Logistic Regression** trên tập test từ AUC **0.7709 → 0.8449 (+7.40 điểm)** và F1 **0.4965 → 0.5894 (+9.29 điểm)** — vì chúng giúp mô hình tuyến tính bắt được mối quan hệ phi tuyến vốn chỉ cây quyết định mới thấy!

#### (b) 34 đặc trưng hành vi theo thời gian ([`features.py`, dòng 39–126](../src/feature_engineering/features.py#L39-L126))
- **Cơ chế chống nhìn tương lai:** Dòng đầu tiên luôn lọc cứng `month.between(-11, 0)`. Test `test_future_invariance` nhét thêm 1 dòng `month = 1` có 1,000,000 giao dịch → kết quả feature **không đổi 1 bit**.
- **Nhóm 1 — Động lực 3 biến (`txn`, `login`, `balance`) × 6 chỉ số = 18 feature:**
  - `*_mean_3m` (TB 3 tháng gần nhất `-2..0`), `*_mean_6m` (`-5..0`), `*_last` (tháng `0`).
  - `*_std_6m`: độ dao động trong 6 tháng.
  - `*_slope_6m`: hệ số góc hồi quy tuyến tính OLS theo tháng (âm = đang suy giảm dần).
  - `*_change_3m`: `(TB 3m gần - TB 3m trước) / (TB 3m trước + 1)` — tốc độ thay đổi tương đối (cộng `+1` ở mẫu số để không chia cho 0).
- **Nhóm 2 — Ma sát dịch vụ 6 tháng = 8 feature:** `complaints_6m`, `support_calls_6m`, `failed_transactions_6m`, `txn_failure_rate_6m`, `failed_logins_6m`, `login_failure_rate_6m`, `unresolved_complaints_6m`, `unresolved_complaint_ratio_6m`.
- **Nhóm 3 — RFM & Kênh giao dịch = 8 feature:** `rfm_frequency_3m`, `rfm_monetary_3m`, `rfm_recency` (số ngày từ giao dịch cuối đến mốc cắt; nếu 12 tháng không có giao dịch nào thì **censor = 361 ngày**), `mobile_share_3m`, `atm_share_3m`, `branch_share_3m`, `auto_debit_share_3m`, `zero_balance`.
- **Quy tắc thiếu lịch sử:** nếu 1 khách có dưới 12 tháng dữ liệu → toàn bộ 34 feature được giữ `NaN` thay vì điền 0 (không nhầm "thiếu log" thành "ngừng giao dịch").

### 4.3. Chọn lọc đặc trưng trên tập `train` & 4 bộ feature

Hàm [`select_temporal()`](../src/feature_engineering/run.py#L64-L98) chạy **chỉ trên `train`**:
1. Tính **Mutual Information (MI)** giữa từng biến hành vi và `churn` (bắt được cả quan hệ phi tuyến).
2. Xếp giảm dần theo MI. Loại biến hằng số (`constant`).
3. Nếu một biến có `|Pearson r| > 0.92` với bất kỳ biến nào đã chọn → đánh dấu `redundant` và bỏ qua (ví dụ `balance_last`, `balance_mean_6m`, `txn_mean_6m`, `rfm_frequency_3m` trong [`reports/week04/feature_selection.csv`](../reports/week04/feature_selection.csv)).
4. Lấy tối đa **12 biến tốt nhất** (`txn_mean_3m`, `auto_debit_share_3m`, `balance_slope_6m`, `complaints_6m`, `balance_change_3m`, `txn_last`, `balance_mean_3m`, `txn_failure_rate_6m`, `rfm_monetary_3m`, `mobile_share_3m`, `support_calls_6m`, `login_std_6m`).

Kết quả đóng gói thành **4 bộ feature** trong `artifacts/feature_sets.json`:
- `static` (**10**): 10 biến Kaggle gốc.
- `static_engineered` (**15**): 10 biến gốc + 5 tỷ số ngân hàng.
- `augmented` (**44**): 10 biến gốc + toàn bộ 34 biến hành vi.
- `selected` (**22**): 10 biến gốc + 12 biến hành vi chọn lọc.

---

## 5. Module 2 — EDA thuần tập Train & 3 phát hiện kinh doanh cốt lõi

Code: [`src/exploratory_data_analysis/run.py`](../src/exploratory_data_analysis/run.py). Toàn bộ bảng/biểu đồ nằm ở [`reports/week02/`](../reports/week02/) (chỉ tính trên 6,000 khách `train`):

1. **Đức (Germany) là "mỏ vàng đang chảy máu"** ([`value_at_risk.csv`](../reports/week02/value_at_risk.csv)):
   - France: 50.7% KH, churn 15.98%, **31.6% Balance-at-Risk**.
   - Spain: 24.1% KH, churn 17.17%, **16.5% Balance-at-Risk**.
   - **Germany:** chỉ **25.2% KH**, nhưng churn **32.23% (lift 1.58×)**, số dư TB 120k → chiếm tới **51.9% tổng Balance-at-Risk**!
2. **Nhóm tuổi trung niên 40–59 là tâm điểm thiệt hại:**
   - Tuổi 39–49: 27.1% KH, churn 30.4%, **40.2% Balance-at-Risk**.
   - Tuổi 49–59: 8.5% KH, churn **55.2%**, **22.9% Balance-at-Risk**.
   - Cộng lại chỉ **35.6% số người** nhưng gánh **63.1% tổng tiền gửi rủi ro**.
3. **Giải mã nghịch lý Zero-Balance & 3–4 sản phẩm** ([`paradox_analysis.csv`](../reports/week02/paradox_analysis.csv)):
   - Nhìn thô tưởng "số dư = 0 ít rời bỏ hơn số dư dương" (13.3% vs 24–26%). Nhưng khi tách theo quốc gia × sản phẩm:
     - **Ở Đức: 0.0% tài khoản có số dư = 0** (mọi nhóm sản phẩm đều có số dư 119k–127k).
     - **Ở Pháp & Tây Ban Nha:** tới **73.7%** và **70.9%** khách dùng **2 sản phẩm** có `balance = 0` — và chính nhóm 2 sản phẩm có churn thấp nhất (`5.7%–8.0%`). Nghịch lý sinh ra do *biến gây nhiễu quốc gia × số sản phẩm* (Simpson's Paradox), **không phải** do "hết tiền thì trung thành"!
   - Nhóm **3–4 sản phẩm** có churn cực cao (`81.2%` ở 3 SP và `100%` ở 4 SP trong tập train — lưu ý mẫu nhỏ `n=170` và `n=36`).

---

## 6. Module 5A — Classification, Calibration, Explainability, Lift & Fairness

Code: [`src/model_development/modeling.py`](../src/model_development/modeling.py).

### 6.1. Huấn luyện 18 cấu hình & nguyên tắc không chọn theo test

Hàm [`fit_models()`](../src/model_development/modeling.py#L170-L238) chạy 3 họ thuật toán (`LogisticRegression`, `RandomForest`, `XGBoost`) × 4 bộ feature + 6 bản `class_weight`/`scale_pos_weight` cho `static` và `static_engineered` (không dùng SMOTE vì tỷ lệ mất cân bằng 3.91:1 ở mức vừa phải, trọng số lớp tránh làm lệch phân phối xác suất).

Mỗi mô hình đều đi qua đúng 3 bước:
1. Fit tiền xử lý + model trên `train` (6,000).
2. Fit **Platt Scaling** (hồi quy logistic 1 biến trên `logit(p_raw)`) trên riêng **`calibration` (1,000)** để kéo xác suất về đúng xác suất thật ngoài đời.
3. Quét **tập `validation` (1,500)** tìm ngưỡng tối ưu F1 (cùng ngưỡng recall ≥ 92% và ngưỡng lợi ích `value_thresholds`).

**Mô hình thắng:** chọn duy nhất theo **Validation F1** (phá hòa bằng AP) → **`XGBoost_static`** (val F1 **0.6508**, threshold **0.2939**).

### 6.2. Tại sao biến hành vi giả lập *không* thắng `XGBoost_static`?

Trên tập test ([`reports/test_models.csv`](../reports/test_models.csv)):
- `XGBoost_static`: **F1 0.6361 | AUC 0.8702 | AP 0.7179 | Brier 0.0992** (`TP=201, FP=125, FN=105, TN=1069`).
- `XGBoost_augmented`: F1 0.6518 | AUC 0.8661 | AP 0.7095 (val F1 chỉ 0.6419).
- `XGBoost_selected`: F1 0.6232 | AUC 0.8650 | AP 0.7052 (val F1 chỉ 0.6355).

**Giải thích thẳng thắn (điểm cộng lớn khi vấn đáp):**
Vì dữ liệu giả lập được sinh **hoàn toàn không đọc nhãn `churn`**, nó chỉ là hàm có nhiễu của `active_member`, `products`, `balance`, `salary`. Cây XGBoost vốn đã nhìn thẳng được các biến gốc đó, nên thêm 34 biến có nhiễu làm tăng nhẹ độ phức tạp mà **không mang thêm thông tin mới độc lập** về nhãn churn gốc. Đây là bằng chứng khoa học cho thấy dự án **không bị data leakage**!

### 6.3. Đọc 4 chỉ số chẩn đoán nâng cao

- **Calibration Reliability** ([`calibration_summary.json`](../reports/calibration_summary.json)):
  - **Brier score** đo sai số bình phương trung bình của xác suất (`0` là hoàn hảo): sau Platt là **0.0992**.
  - **ECE (Expected Calibration Error)**: trung bình độ lệch giữa xác suất dự đoán và tỷ lệ churn thực tế theo 10 bin → chỉ **0.0120 (1.2%)**. Nghĩa là khi model báo *"khách này 40% rủi ro"*, trong thực tế khoảng 40% khách giống vậy rời bỏ thật → **an toàn để nhân vào công thức tiền $EV_i$!**
- **Decile Lift & Cumulative Gains** ([`decile_lift.csv`](../reports/decile_lift.csv)):
  - Xếp 1,500 khách test giảm dần theo điểm rủi ro và chia 10 phần đều (mỗi decile = 150 KH).
  - **Decile 1 (top 10%)**: 128/150 khách rời bỏ thật (**85.3%** vs mức chung **20.4%**) → **Lift = 4.18×**, gom **41.8% tổng churners** và **42.7% Balance-at-Risk**.
  - **Top 20% (Decile 1+2)**: gom **63.1% churners** và **64.0% Balance-at-Risk**.
- **TreeSHAP Explainability** ([`_feature_contributions`](../src/model_development/modeling.py#L251-L276), [`explain_row`](../src/model_development/modeling.py#L279-L304)):
  - Gọi trực tiếp `booster.predict(DMatrix, pred_contribs=True)` của XGBoost để lấy đóng góp chính xác từng biến vào log-odds rủi ro của từng khách hàng.
  - Tự động **cộng gộp các biến one-hot** (`country_France + country_Germany + country_Spain` → 1 dòng duy nhất `country`) để nhân viên ngân hàng đọc dễ hiểu.
  - Top biến quan trọng nhất toàn cục ([`feature_importance.csv`](../reports/feature_importance.csv)): `age` (**0.850**), `products_number` (**0.754**), `active_member` (**0.432**), `country` (**0.251**), `gender` (**0.240**), `balance` (**0.228**).
- **Subgroup Fairness Audit** ([`fairness_audit.csv`](../reports/fairness_audit.csv)):
  - So sánh tỷ lệ gắn cờ (`flag_rate`), `recall`, `fpr`, `roc_auc` giữa các nhóm: `Germany` bị gắn cờ **39.6%** vs `France` **15.4%**; `Female` **27.8%** vs `Male` **16.4%**; tuổi `49–59` **78.7%**. Mô hình không phân biệt ác ý — nó phản ánh tỷ lệ churn lịch sử khác nhau — nhưng **cần kiểm duyệt pháp lý & công bằng** trước khi áp dụng tự động trong ngân hàng thật.

---

## 7. Module 5B — Clustering: Chọn `k` thế nào & Đặt tên cụm ra sao?

Đây là phần rất nhiều bạn hay mơ hồ. Toàn bộ code nằm tại [`src/model_development/segments.py`](../src/model_development/segments.py).

### 7.1. Nguyên tắc sắt: Cấm dùng nhãn `churn` khi học cụm & đặt tên

Hàm [`BalancedFeatureSpace.fit()`](../src/model_development/segments.py#L155-L157) chặn cứng ngay dòng đầu:
```python
if y is not None:
    raise ValueError("Clustering feature transformer must never receive churn labels")
```
Chỉ **sau khi** đã khóa xong tâm cụm và tên persona, ta mới nối nhãn `churn` vào để **mô tả kết quả** (descriptive evaluation).

### 7.2. Vì sao phải cân bằng phương sai 50/50 (`BalancedFeatureSpace`)?

Khi gộp 10 biến hồ sơ gốc (8 số + one-hot `country`/`gender` → 13 cột sau OHE) với 9 biến hành vi (`rfm_recency`, `rfm_frequency_3m`, `rfm_monetary_3m`, `login_mean_3m`, `txn_change_3m`, `mobile_share_3m`, `complaints_6m`, `failed_logins_6m`, `auto_debit_share_3m`), nhóm nào có nhiều cột hơn sẽ **áp đảo khoảng cách Euclid** của K-Means.

[`BalancedFeatureSpace`](../src/model_development/segments.py#L142-L187) giải quyết bằng 2 bước:
1. Chuẩn hóa từng nhóm riêng (`median impute → signed_log1p → StandardScaler`, `OneHotEncoder` cho biến phân loại).
2. Nhân hệ số tỷ lệ sao cho **tổng phương sai nhóm Gốc = 50% và tổng phương sai nhóm Hành vi = 50%**:
   $$s_{\text{orig}} = \sqrt{\frac{0.5}{\sum \text{Var}(X_{\text{orig}})}}, \qquad s_{\text{beh}} = \sqrt{\frac{0.5}{\sum \text{Var}(X_{\text{beh}})}}$$

### 7.3. Cách *chọn số cụm `k`*: Vì sao báo cáo cả `k = 2` lẫn `k = 4`?

Project cố ý tách bạch **2 góc nhìn** (đều công khai trong [`reports/segmentation.json`](../reports/segmentation.json)):

1. **Góc nhìn Thống kê thuần túy (`_run_behavioral_kmeans`, [dòng 309–354](../src/model_development/segments.py#L309-L354)):**
   - Chạy K-Means `k = 2..6` trên 7 biến RFM/hành vi, đo 3 tiêu chí trên tập `validation`:
     - **Silhouette Score** (càng cao càng tách bạch).
     - **Min cluster share >= 5%** (không để sinh ra cụm quá bé vô dụng).
     - **Bootstrap ARI >= 0.75** (lấy mẫu lại có hoàn lại tập `train` 5 lần, fit lại K-Means từ đầu và đo độ đồng thuận nhãn trên `validation` — kiểm chứng cụm không phải do ăn may seed).
   - Kết quả ([`cluster_selection.csv`](../reports/cluster_selection.csv)): **`k = 2` thắng tuyệt đối** (Silhouette **0.281**, min share **36.9%**, median ARI **0.992**).
   - *Vấn đề kinh doanh:* `k = 2` chỉ chia đôi "tương tác cao / tương tác thấp" — **quá thô** để ngân hàng cá nhân hóa kênh liên hệ và ngân sách.

2. **Góc nhìn Hành động kinh doanh (`k = 4` Combined Balanced K-Means):**
   - Dùng `actionable_k = 4` trên không gian cân bằng 50/50 (Gốc + Hành vi).
   - **Đánh đổi được báo cáo trung thực:** Silhouette hình học giảm xuống **0.071** (do không gian kết hợp nhiều chiều vốn chồng lấn hơn), nhưng cả 4 cụm đều **rất cân bằng** (cụm nhỏ nhất chiếm **17.8%** tập test) và mang đủ cả 2 chiều **tiền gửi + mức độ hoạt động** để thiết kế chiến dịch!

3. **Đối chứng thứ 2 — Hierarchical Ward Surrogate (`_run_ward_hierarchical`, [dòng 357–403](../src/model_development/segments.py#L357-L403)):**
   - Fit phân cụm thứ bậc **Ward linkage** trên mẫu con 2,500 khách hàng `train` (vẽ `dendrogram.png`).
   - Vì Ward không có hàm `.predict()` gốc cho khách hàng mới, project tính **tâm cụm (centroid)** của 4 nhánh và gán điểm mới vào tâm gần nhất — gắn nhãn minh bạch là `ward_nearest_centroid_surrogate`.

4. **Đối chứng khoa học A/B/C/D (`_run_abcd_ablation`, [dòng 406–514](../src/model_development/segments.py#L406-L514)):**
   Trả lời câu hỏi *"liệu ghép thêm biến hành vi vào hồ sơ gốc có thật sự tốt hơn không?"*:
   - **A (`original_only`):** chỉ 10 biến gốc → độ tách churn trên test ở `k=4`: **0.0330**.
   - **B (`behavioral_only`):** chỉ 9 biến hành vi → độ tách churn: **0.0048**.
   - **C (`combined_balanced`):** ghép 50/50 gốc + hành vi → độ tách churn: **0.0381** (cao nhất!).
   - **D (`permutation_control`):** giữ nguyên biến gốc, **xáo trộn ngẫu nhiên các dòng hành vi** qua 3 seed (`101, 211, 307`) → độ tách churn rớt còn **0.0112**.
   - **Kết luận:** `C` vượt `D` **gấp 3.4×**, chứng minh cấu trúc ghép nối đúng giữa khách hàng và hành vi (không phải do "thêm chiều cho nhiều") tạo ra phân cụm ý nghĩa hơn.

### 7.4. Cách *đặt tên 4 Persona* (từng bước trong code — không hề nhìn nhãn churn!)

Hàm [`_name_actionable_personas()`](../src/model_development/segments.py#L263-L306) chạy **100% trên centroid tập `train`** theo ma trận **2×2 Balance × Engagement**:

1. Tính trung bình 12 biến mô tả cho mỗi cụm `0, 1, 2, 3`, sau đó chuẩn hóa thành z-score giữa 4 cụm.
2. Tính điểm mức độ hoạt động tổng hợp:
   $$\text{activity\_score} = z(\text{active\_member}) + z(\text{rfm\_frequency\_3m}) + z(\text{login\_mean\_3m})$$
3. Sắp xếp 4 cụm giảm dần theo **`balance` trung bình**:
   - **Cặp 2 cụm giàu (High Balance):**
     - Cụm có `activity_score` **cao hơn** → **`Affluent Active Savers`** *(Gửi nhiều, dùng đều)*
     - Cụm có `activity_score` **thấp hơn** → **`Affluent Dormant Savers`** *(Gửi nhiều nhưng đang "ngủ đông")*
   - **Cặp 2 cụm số dư thấp hơn (Lower Balance):**
     - Cụm có `activity_score` **cao hơn** → **`Engaged Digital Core`** *(Số dư vừa phải nhưng tương tác số mạnh nhất)*
     - Cụm có `activity_score` **thấp hơn** → **`Passive Multi-Product`** *(Ít login, nhưng giữ ~2 sản phẩm và nhiều auto-debit)*

> [!TIP]
> **Bài học thực tế từng gặp trong chính project này:**
> Lúc đầu nếu đặt tên theo tổng `complaints_6m + failed_logins_6m` thô, cụm tương tác nhiều nhất (`Engaged Digital Core`) bị gọi nhầm là *"High-Friction Service Risk"* chỉ vì người dùng đăng nhập gấp 4 lần nên *số lượng* lỗi tuyệt đối cũng cao hơn — dù tỷ lệ churn thực tế của họ thấp nhất (**11.3%**)! Chuyển sang chuẩn ma trận **2×2 Balance × Engagement** đã loại bỏ hoàn toàn sai lầm này.

**Kết quả sau khi nối nhãn `churn` vào kiểm chứng (tập `test`, `n = 1,500`, [`segment_integration.csv`](../reports/segment_integration.csv)):**

| Cluster (train) | Persona | Số dư TB | Active % | Txn / 3m | Login / 3m | Recency | Test `n` | Test Churn % | Lift | Balance-at-Risk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cluster 2 | **Affluent Dormant Savers** | 99,241 | 20.7% | 12.7 | 4.6 | 11.0d | 289 (19.3%) | **29.76%** | **1.46×** | **7.19M** |
| Cluster 0 | **Affluent Active Savers** | 101,079 | 68.9% | 63.6 | 15.7 | 1.3d | 467 (31.1%) | **26.98%** | **1.32×** | **11.75M** |
| Cluster 1 | **Passive Multi-Product** | 50,314 | 20.8% | 17.2 | 5.8 | 8.2d | 267 (17.8%) | **14.98%** | **0.73×** | **3.23M** |
| Cluster 3 | **Engaged Digital Core** | 54,840 | 72.9% | 75.1 | 17.6 | 1.1d | 477 (31.8%) | **11.32%** | **0.55×** | **4.54M** |

**Điểm đắt giá:** Hai nhóm *Affluent* chỉ chiếm **50.4% số khách** nhưng gánh **69.3% tổng churners** và **70.9% tổng tiền gửi bị đe dọa**.

---

## 8. Quyết định giữ chân khách hàng: Làm gì với từng nhóm & Tối ưu ngân sách

### 8.1. Bước 1 — Ma trận hành động `Risk Tier × Persona` (12 ô quyết định)

Xác suất rời bỏ (từ Branch A) trả lời **"Khẩn cấp cỡ nào?"** (`High >= 0.50`, `Medium 0.25–0.50`, `Low < 0.25`). Persona (từ Branch B) trả lời **"Nói chuyện kiểu gì, qua kênh nào?"** (`PLAYBOOK` tại [`segments.py`, dòng 77–106](../src/model_development/segments.py#L77-L106)).

Kết quả thực tế trên 1,500 khách `test` ([`reports/risk_persona_matrix.csv`](../reports/risk_persona_matrix.csv)):

| Mức độ ưu tiên | Risk Tier | Persona | `n` | Churn thật | Balance-at-Risk | Kênh & Chi phí/KH | Hành động đề xuất |
|---|---|---|---:|---:|---:|---|---|
| **P1 — Immediate** | High | Affluent Active Savers | 74 | 75.7% | **5.12M** | In-app banner + email (20) | Gói loyalty, ưu đãi tái tục tiết kiệm, tư vấn tài sản |
| **P1 — Immediate** | High | Affluent Dormant Savers | 76 | 71.1% | **4.37M** | Gọi RM trực tiếp + email (30) | Review quan hệ, khớp lãi suất, ưu đãi kích hoạt lại |
| **P2 — High** | High | Engaged Digital Core | 29 | 86.2% | 2.45M | In-app nudge + push (8) | Mẹo số tự động, cashback milestone, hỗ trợ mượt |
| **P2 — High** | High | Passive Multi-Product | 22 | 90.9% | 1.81M | SMS / email chi phí thấp (10) | Khảo sát nhu cầu, kiểm tra auto-debit, nudge onboarding |
| **P2 — High** | Medium | Affluent Active Savers | 76 | 39.5% | 2.48M | In-app banner + email (20) | Gói loyalty, ưu đãi tái tục tiết kiệm |
| **P2 — High** | Medium | Affluent Dormant Savers | 57 | 31.6% | 1.69M | Gọi RM trực tiếp + email (30) | Review quan hệ, ưu đãi kích hoạt lại |
| **P3 — Standard** | Medium | Passive Multi-Product | 21 | 28.6% | 0.28M | SMS / email chi phí thấp (10) | Tự động hóa nhắc nhở, khảo sát nhanh |
| **P3 — Standard** | Medium | Engaged Digital Core | 15 | 33.3% | 0.25M | In-app nudge + push (8) | Gợi ý tính năng app chi phí thấp |
| **P4 — Monitor** | Low | Cả 4 Persona | 1,130 | 5.5–12.6% | 8.24M | Không chủ động chi ngân sách | **Chỉ theo dõi** — tránh đốt tiền ưu đãi vào người vốn trung thành |

*(Lưu ý: ở nhóm `High`, khách `Engaged Digital Core` có `n=29` nhưng churn tới `86.2%` — đây thường là các trường hợp đặc biệt như tuổi 50 hoặc có 3–4 sản phẩm, minh họa rõ lý do **không bao giờ dùng mỗi cluster để loại trừ rủi ro**, mà phải ghép `Risk × Persona`!)*

### 8.2. Bước 2 — Nên chi ngân sách cho ai trước? (Expected Net Value & Greedy Knapsack)

Code tại [`src/model_development/policy.py`](../src/model_development/policy.py). Công thức giá trị ròng kỳ vọng nếu liên hệ khách hàng $i$:

$$EV_i = p_i \cdot q \cdot V_i - C_i$$

Trong đó:
- $p_i$: xác suất churn đã calibrate (Platt) của khách hàng $i$.
- $q$: tỷ lệ giữ chân thành công tăng thêm (mặc định kịch bản `0.20 = 20%`, có kiểm tra nhạy cảm `5%, 20%, 60%`).
- $V_i$: giá trị giữ chân được (`500` ở kịch bản đồng nhất, hoặc **`clv_proxy`** phân hóa từng người trong `[100, 2500]`).
- $C_i$: chi phí liên hệ (`10` đồng nhất, hoặc `8 / 10 / 20 / 30` theo `PLAYBOOK`).

**Tại sao `V` đồng nhất không đủ?**
Nếu ai cũng có `V = 500` và `C = 10`, thì $EV_i = 100 p_i - 10$ là hàm tăng tuyến tính theo $p_i$ → chọn top `EV_i` **trùng hệt** chọn top rủi ro (`value_budget == risk_budget`, đều bắt 193 TP và lãi kịch bản 16,300).

**Ví dụ cụ thể vì sao CLV-weighted thông minh hơn:**
Giả sử chỉ đủ ngân sách gọi **1 trong 2 người** (chi phí đều là `10`):
- **Khách A (tài khoản số dư 0, `V = 165`):** rủi ro rất cao $p_A = 0.85$ → $EV_A = 0.85 \times 0.20 \times 165 - 10 = \mathbf{18.05}$.
- **Khách B (tài khoản số dư 150k, `V = 1,450`):** rủi ro vừa $p_B = 0.55$ → $EV_B = 0.55 \times 0.20 \times 1,450 - 10 = \mathbf{149.50}$.

Chiến lược chỉ nhìn rủi ro chọn **A** (dễ bắt trúng churn hơn, nhưng tài khoản rỗng!). Chiến lược **`EV_i / C_i`** ([`capped_heterogeneous`](../src/model_development/policy.py#L65-L102)) chọn **B** (giá trị mang về gấp **8.3×**!).

### 8.3. Kết quả Budget Frontier (tập `test`, `q = 20%`, [`budget_frontier.csv`](../reports/budget_frontier.csv))

| Ngân sách | `risk_budget` (TP / Net CLV / Balance Saved) | `clv_value_budget` (TP / Net CLV / Balance Saved) | Chênh lệch Net CLV |
|---:|---|---|---:|
| **500** (50 KH) | 48 TP / 9,391 / 0.78M | 44 TP / **13,132** / **1.13M** | **+39.8%** |
| **1,000** (100 KH) | 93 TP / 17,860 / 1.55M | 83 TP / **22,294** / **2.05M** | **+24.8%** |
| **3,000** (300 KH) | 193 TP / 37,718 / 3.42M | 169 TP / **40,866** / **3.87M** | **+8.3% (+449K tiền gửi)** |
| **6,000** (600 KH) | 254 TP / 48,530 / 4.55M | 238 TP / **50,144** / **4.80M** | +3.3% |
| **8,000** (800 KH) | 282 TP / **52,784** / 5.08M | 263 TP / 52,047 / **5.10M** | −1.4% (đã gần bão hòa) |

**Thông điệp vàng cho ban giám đốc:** Khi ngân sách eo hẹp (thực tế mọi ngân hàng đều vậy), **tối ưu theo giá trị CLV thắng rõ rệt** — chấp nhận bắt ít đầu người hơn (`169` vs `193` TP) để bảo vệ nhiều tiền gửi và ROI hơn.

---

## 9. Module 6 — Triển khai FastAPI v2.1 & Streamlit Workbench 6 trang

- **Backend ([`src/model_deployment/service.py`](../src/model_deployment/service.py)):** 15 endpoints, chặn rò rỉ nhãn `churn`, hỗ trợ CORS, validate bằng Pydantic (`404`/`422`).
  - Tra cứu & dự đoán: `GET /customers/directory` (lọc theo `country`, `risk_tier`, `persona`), `GET /predict/{id}`, **`POST /predict`** (chấm điểm KH mới/What-If, tự tính `static_engineered`, trả về `profile`, `risk_score`, `risk_tier`, `persona`, `top_drivers`, `clv_proxy`, `playbook`).
  - Dữ liệu phân tích: `GET /health`, `/eda`, `/overview`, `/explain`, `/fairness`, `/segments`, `/segments/comparison`, `/segments/matrix`, `/campaign?value_mode=uniform|clv`, `/policy/frontier`, `/monitoring`, `/docs` (Swagger UI).
- **Frontend ([`src/model_deployment/dashboard.py`](../src/model_deployment/dashboard.py)):** HTTP client thuần (không load trực tiếp file model), gồm 6 trang tương ứng đúng mạch thuyết trình:
  1. `Executive Overview` · 2. `Bank-Staff Lookup & What-If` · 3. `Explainability & Fairness` · 4. `Segmentation & Personas` · 5. `Campaign & Budget Frontier` · 6. `Monitoring & Governance`.
- **Chạy local:** `.venv/bin/python launch_demo.py` | **Deploy cloud:** [`Dockerfile`](../Dockerfile) + [`Dockerfile.dashboard`](../Dockerfile.dashboard) + [`render.yaml`](../render.yaml) (chi tiết tại [`docs/DEPLOYMENT.md`](DEPLOYMENT.md)).

---

## 10. Module 7 — Giám sát mô hình 4 trụ & Chính sách Retraining

Code: [`src/model_monitoring/monitoring.py`](../src/model_monitoring/monitoring.py) và [`src/model_monitoring/batch.py`](../src/model_monitoring/batch.py). Sau khi deploy, dữ liệu khách hàng luôn thay đổi — hệ thống theo dõi **4 trụ** so với tham chiếu tập `train`:

| Trụ giám sát | Thước đo | Ngưỡng cảnh báo (`n >= 200`) | Ý nghĩa thực tế |
|---|---|---|---|
| **1. Input Feature Drift** | Numeric **PSI** (decile bins + bin missing) / Categorical **TV** | `PSI >= 0.25` hoặc `TV >= 0.15` | Đầu vào đã lệch phân phối (vd khách hàng già hơn, ít active hơn) |
| **2. Prediction Score Drift** | **PSI** của xác suất churn dự đoán | `PSI >= 0.20` | Phân bố điểm rủi ro bị dịch chuyển bất thường (không cần nhãn thật!) |
| **3. Clustering Stability** | **TV** tỷ trọng 4 persona & tỷ lệ khoảng cách **p95** tới tâm cụm | `TV >= 0.15` hoặc `p95 ratio >= 1.25` | Khách hàng đang rời xa cấu trúc persona cũ |
| **4. Delayed-Label Quality** | Độ tụt **F1** so với validation | `F1 tụt > 0.10` (`>= 200` nhãn, `>= 30`/lớp) | Chất lượng dự đoán thật suy giảm sau khi có nhãn trễ |

**Kết quả kiểm chứng ([`reports/monitoring_summary.csv`](../reports/monitoring_summary.csv)):**
- `replay_1`, `replay_2`, `replay_3` (500 KH/batch bình thường): **0 cảnh báo**, Score PSI `0.014–0.025`, Cluster TV `0.008–0.029`, F1 ổn định `0.622–0.654`.
- `controlled_shift` (già thêm +15 tuổi, `active = 0`): **2 feature alerts**, **Score PSI = 1.410** → `review_trigger = True`.
- `engagement_friction_shift` (giảm 70% giao dịch/login, tăng khiếu nại & lỗi đăng nhập): **5 feature alerts**, **Cluster TV = 0.206** → `review_trigger = True`.

**Nguyên tắc quản trị:** cảnh báo **không bao giờ tự động retrain**. Đội vận hành phải kiểm tra đường ống dữ liệu → xác nhận tính dai dẳng → chờ nhãn trễ đủ mẫu → train ứng viên & đánh giá độc lập → con người duyệt rồi mới thay model.

---

## 11. Module 8 — Tái lập, Notebooks, Kiểm thử & Split phụ

- **4 Jupyter Notebooks đã chạy sẵn output & biểu đồ:**
  - [`01_data_generation_cleaning_eda.ipynb`](../notebooks/01_data_generation_cleaning_eda.ipynb) (Modules 1–3)
  - [`02_feature_engineering_and_classification.ipynb`](../notebooks/02_feature_engineering_and_classification.ipynb) (Modules 4 & 5A)
  - [`03_segmentation_and_retention_policy.ipynb`](../notebooks/03_segmentation_and_retention_policy.ipynb) (Module 5B & Policy)
  - [`04_model_monitoring_and_governance.ipynb`](../notebooks/04_model_monitoring_and_governance.ipynb) (Module 7)
- **Kiểm tra độ vững trên split thứ 2 (`seed = 2029`):** [`reproduce_secondary.py`](../reproduce_secondary.py) tạo bản sao tạm, đổi seed chia tập và chạy lại toàn bộ → chọn `RandomForest_static` (test F1 `0.6176`, AUC `0.8500`), đồng thời **tái lập đúng** bước nhảy của `static_engineered` (LR test AUC `0.7682 → 0.8311`, RF F1 `0.6176 → 0.6340`). Kết quả tại [`reports/secondary_seed2029/`](../reports/secondary_seed2029/).
- **19 test tự động (`pytest`):** [`tests/test_validity.py`](../tests/test_validity.py) (13 test chống leakage/đối khớp) + [`tests/test_dashboard_api.py`](../tests/test_dashboard_api.py) (6 test API v2.1) + [`smoke_http.py`](../smoke_http.py) (test Uvicorn HTTP thật).
- **Sinh PDF & PPTX tự động:** `.venv/bin/python make_deliverables.py` ([`make_deliverables.py`](../make_deliverables.py)) — thiết kế đọc 100% động từ `reports/`, không hardcode con số nào *(lưu ý: thư mục `deliverables/` và `src/reporting_presentation/` hiện không có trên đĩa tại bản làm việc này).*

---

## 12. Bộ câu hỏi vấn đáp khó nhất & Cách trả lời chắc điểm

1. **"Tại sao không dùng dữ liệu giả lập để tăng AUC của XGBoost?"**
   → *Vì chúng em cố ý sinh dữ liệu 100% label-free (có unit test đảo nhãn `test_label_flip`). Nếu một bài sinh dữ liệu giả lập rồi AUC vọt lên 0.99, đó là dấu hiệu đã nhét nhãn `churn` vào dữ liệu giả (data leakage). Ngược lại, 5 tỷ số nghiệp vụ từ dữ liệu gốc (`static_engineered`) tăng LR +7.4 điểm AUC một cách sạch sẽ.*
2. **"Tại sao Silhouette của `k = 4` (0.071) thấp hơn `k = 2` (0.281) mà vẫn dùng `k = 4`?"**
   → *Chúng em báo cáo minh bạch cả hai: `k = 2` tối ưu về mặt hình học (ARI 0.992), nhưng quá thô để cá nhân hóa ưu đãi. `k = 4` trên không gian cân bằng 50/50 đánh đổi độ tách hình học lấy tính hành động kinh doanh (4 persona cân bằng >= 17.8%, tách churn gấp 3.4× đối chứng ngẫu nhiên).*
3. **"Đặt tên Persona có bị cảm tính hay nhìn trước nhãn churn không?"**
   → *Hoàn toàn không. Hàm `_name_actionable_personas()` chỉ nhận z-score centroid của tập `train` theo ma trận 2×2 Balance × Engagement; nhãn `churn` chỉ được nối vào sau khi đóng băng cụm.*
4. **"Vì sao `clv_value_budget` bắt ít churner hơn (169 vs 193) mà vẫn được chọn?"**
   → *Mục tiêu ngân hàng là tối đa hóa giá trị ròng bảo vệ được trên mỗi đồng ngân sách, không phải đếm đầu người rời bỏ. Với cùng chi phí 3,000, `clv_value_budget` mang về **40,866 net CLV (+8.3%)** và bảo vệ **+449K tiền gửi** so với chỉ xếp hạng theo rủi ro.*
5. **"Tại sao phải tách riêng tập `calibration` 1,000 dòng?"**
   → *Nếu vừa chọn ngưỡng vừa calibrate trên cùng tập `validation`, xác suất và F1 sẽ bị lạc quan giả. Tách riêng `calibration` đảm bảo Platt scaling không bị overfit (ECE chỉ `0.0120`), nên con số $p_i$ đáng tin cậy khi nhân vào công thức tiền $EV_i$.*
6. **"Làm sao biết số dư = 0 không phải lỗi dữ liệu?"**
   → *Nhờ phân tích `paradox_analysis.csv`: Đức có 0% số dư 0, còn Pháp và Tây Ban Nha có 71–74% khách 2 sản phẩm có số dư 0 và chính họ trung thành nhất (churn 5.7–8.0%). Xóa nhóm này sẽ làm sai lệch mô hình.*
7. **"Tại sao `Germany` và `Female` bị gắn cờ rủi ro cao hơn? Có thiên vị không?"**
   → *Fairness audit cho thấy flag rate bám sát chênh lệch churn quan sát được trong dữ liệu gốc (Đức 31.9% vs Pháp 16.3%; Nữ 25.9% vs Nam 15.5%). Tuy nhiên trước khi triển khai thật tại ngân hàng, cần đánh giá tuân thủ pháp lý, cân nhắc bỏ biến nhạy cảm `gender` hoặc hiệu chỉnh ngưỡng theo nhóm.*
8. **"Hạn chế lớn nhất của project là gì?"**
   → *Ba hạn chế minh bạch: (1) dữ liệu Kaggle không có timestamp nên chưa kiểm chứng được chân trời quý tới; (2) dữ liệu hành vi là mô phỏng nên chưa thay thế được log giao dịch thật; (3) `clv_proxy`, chi phí và tỷ lệ giữ chân `q` là giả định kịch bản, cần A/B test có nhóm đối chứng để đo hiệu quả nhân quả thực sự.*
