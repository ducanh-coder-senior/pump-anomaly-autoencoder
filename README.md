# Phát hiện bất thường cho bơm xuất P-101 bằng Autoencoder

**Anomaly detection on pressure, temperature and level transmitter signals using Autoencoder neural networks**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)

Mã nguồn đi kèm báo cáo *“Nghiên cứu phương pháp phát hiện bất thường trên tín hiệu đo lường của thiết bị truyền tín hiệu áp suất, nhiệt độ và mức sử dụng mạng nơ-ron Autoencoder”*, học phần **Trí tuệ nhân tạo nâng cao**, Trường Đại học Giao thông vận tải TP. Hồ Chí Minh.

Dự án mô phỏng bơm xuất P-101 trên giàn khai thác dầu khí ngoài khơi với bốn kênh đo (áp suất xả PT-101, nhiệt độ ổ trục TT-101, mức bể đệm LT-101, dòng điện động cơ II-101), chèn có kiểm soát 17 kịch bản sự cố, so sánh năm phương pháp phát hiện bất thường trên năm lần lặp độc lập và trình diễn kết quả bằng một giao diện giám sát kiểu SCADA.

![Giao diện giám sát khi có báo động](docs/images/scada_alarm.png)

## Mục lục

1. [Điểm chính](#điểm-chính)
2. [Phương pháp](#phương-pháp)
3. [Kết quả](#kết-quả)
4. [Cài đặt](#cài-đặt)
5. [Sử dụng](#sử-dụng)
6. [Tái lập thí nghiệm và kiểm thử](#tái-lập-thí-nghiệm-và-kiểm-thử)
7. [Cấu trúc mã nguồn](#cấu-trúc-mã-nguồn)
8. [Hạn chế](#hạn-chế)
9. [Nhóm thực hiện](#nhóm-thực-hiện)

## Điểm chính

- **Học không cần nhãn sự cố.** Autoencoder chỉ được huấn luyện trên dữ liệu vận hành bình thường; điểm bất thường là sai số tái tạo của cửa sổ 30 mẫu × 4 kênh.
- **Bộ mô phỏng có liên kết vật lý** giữa các kênh và danh mục 17 kịch bản: 8 sự cố thiết bị, 8 sự cố cảm biến và 1 tình huống đổi chế độ vận hành bình thường dùng để đo báo động giả.
- **Quy trình đánh giá chặt chẽ:** chia dữ liệu theo thời gian (60 % huấn luyện, 10 % hiệu chuẩn ngưỡng, 30 % kiểm thử), ngưỡng ở phân vị 99,5, cảnh báo chỉ phát sau 3 cửa sổ liên tiếp, đánh giá ở cấp cửa sổ và cấp sự kiện, kiểm định McNemar và Wilcoxon.
- **Đề xuất cải tiến:** kết hợp Autoencoder với một luật phát hiện cảm biến kẹt giá trị.
- **Ứng dụng giám sát** bằng Streamlit: đồng hồ kim, sơ đồ P&ID theo ISA-5.1, đồ thị xu hướng, chèn sự cố trực tiếp, chế độ trình diễn.
- **Tái lập được:** mọi thí nghiệm cố định theo seed; 125 bài kiểm thử phần lõi và 17 bài kiểm thử giao diện bằng trình duyệt thật.

## Phương pháp

![Quy trình thực nghiệm](docs/images/pipeline.png)

| Phương pháp | Vai trò | Ý tưởng |
|---|---|---|
| Z-score | Đối chứng truyền thống | Độ lệch chuẩn hóa lớn nhất trong cửa sổ |
| Isolation Forest | Học máy cổ điển | Cô lập mẫu bằng 200 cây ngẫu nhiên trên cửa sổ làm phẳng |
| **Autoencoder** | Phương pháp chính | Mạng Dense 120–64–16–64–120, điểm = sai số tái tạo (MSE) |
| LSTM-Autoencoder | Mô hình học sâu thứ hai | Mã hóa–giải mã LSTM theo thời gian |
| **Autoencoder + luật kẹt** | Đề xuất cải tiến | Autoencoder kết hợp luật phát hiện kênh đứng yên |

Mọi phương pháp dùng chung bộ chuẩn hóa và cùng cách đặt ngưỡng (phân vị 99,5 trên tập hiệu chuẩn bình thường) để so sánh công bằng.

![Kiến trúc hai mạng nơ-ron](docs/images/architecture.png)

## Kết quả

Trung bình năm lần lặp, mỗi lần 14 ngày dữ liệu, 80 sự cố thật và 5 lần đổi chế độ vận hành.

| Phương pháp | Precision | Recall | F1 | AUC | Báo giả (%) | Sự cố phát hiện | Báo giả khi đổi chế độ | Độ trễ trung vị (phút) |
|---|---|---|---|---|---|---|---|---|
| Z-score | 0,935 | 0,424 | 0,579 | 0,735 | 1,87 | 59/80 | 1/5 | 7,0 |
| Isolation Forest | 0,846 | 0,209 | 0,327 | 0,727 | 2,45 | 55/80 | 1/5 | 20,7 |
| **Autoencoder** | 0,990 | 0,390 | 0,558 | 0,705 | **0,23** | 72/80 | **0/5** | 5,2 |
| LSTM-Autoencoder | 0,972 | **0,545** | **0,696** | **0,788** | 0,95 | 70/80 | 3/5 | 4,7 |
| **Autoencoder + luật kẹt** | **0,991** | 0,437 | 0,605 | 0,739 | **0,23** | **76/80** | **0/5** | **3,4** |

- Autoencoder phát hiện nhiều sự cố hơn có ý nghĩa thống kê so với Z-score (McNemar, p = 0,001) và Isolation Forest (p = 0,0002); không khác biệt có ý nghĩa so với LSTM-Autoencoder (p = 0,69).
- LSTM-Autoencoder có F1 và AUC cao nhất nhưng báo giả ở 3/5 lần đổi chế độ vận hành bình thường.
- Trên cùng dữ liệu, ngưỡng cố định kiểu SCADA chỉ phát hiện 26/80 sự cố.
- Điểm yếu còn lại: sự cố cảm biến phản hồi chậm.

![Precision, Recall và F1 của năm phương pháp](docs/images/metrics.png)

![Tỷ lệ phát hiện theo loại sự cố](docs/images/detection_matrix.png)

Số liệu đầy đủ nằm trong [`results/experiment.json`](results/experiment.json) và hiển thị trong tab **Phân tích** của ứng dụng.

## Cài đặt

Yêu cầu Python 3.11 trở lên.

```bash
git clone https://github.com/ducanh-coder-senior/pump-anomaly-autoencoder.git
cd pump-anomaly-autoencoder
python -m pip install -r requirements.txt
```

Chỉ cần cho kiểm thử giao diện bằng trình duyệt thật:

```bash
python -m playwright install chromium
```

## Sử dụng

```bash
python -m streamlit run app.py
```

Mở địa chỉ http://localhost:8501. Trên Windows có thể nhấp đúp `chay_ung_dung.bat`. Mô hình đã huấn luyện có sẵn trong `artifacts/bundle/`, nên ứng dụng dùng được ngay; nếu thư mục này bị xóa, lần chạy đầu sẽ tự huấn luyện lại (khoảng 1–2 phút).

| Tab | Chức năng |
|---|---|
| Giám sát SCADA | Đồng hồ kim, sơ đồ P&ID, xu hướng 4 kênh, bảng báo động; tạm dừng, phiên mới, chèn sự cố ngẫu nhiên, tốc độ 1×/10×/60× |
| Tùy chỉnh | Ba chế độ chèn sự cố (tự động giấu nhãn, chỉnh tay, chọn từ danh sách), chế độ trình diễn, ngưỡng cảnh báo, độ nhạy và mô hình quyết định |
| Phân tích | Kết quả thí nghiệm năm seed: so sánh tổng thể, theo loại sự cố, theo kênh, độ trễ, ROC, kiểm định thống kê |
| Báo cáo | Xuất CSV, Excel, ảnh PNG và bản tóm tắt phiên |
| Nhật ký | Lịch sử sự cố, có thể hiện đáp án của chế độ tự động |
| Danh mục sự cố | 17 loại sự cố, dấu hiệu nhận biết và giới hạn chỉnh tay |

**Kịch bản trình diễn nhanh:** tab *Tùy chỉnh* → chọn *Chọn từ danh sách* → *Tạo phiên mới* → chọn *Van nghẹt / đóng một phần* → *Chèn sự cố*, rồi quay lại tab *Giám sát SCADA*. Báo động xuất hiện sau vài giây ở tốc độ 60×.

![Tab Phân tích](docs/images/analysis_tab.png)

## Tái lập thí nghiệm và kiểm thử

```bash
python -m core.experiment          # thí nghiệm 5 seed, ghi results/experiment.json
python -m core.experiment --fast   # bản chạy thử nhanh
python -m core.training            # huấn luyện lại mô hình dùng cho ứng dụng
python -m pytest                   # 125 bài kiểm thử phần lõi
python -m pytest -m e2e            # 17 bài kiểm thử giao diện bằng trình duyệt thật
python -m analysis.fixed_threshold # so sánh với ngưỡng cố định kiểu SCADA (mục 4.2 của báo cáo)
python -m analysis.sensitivity     # phân tích độ nhạy tham số (mục 4.7 của báo cáo, khoảng 6 phút)
```

## Cấu trúc mã nguồn

```
.
├── app.py                 điểm khởi động ứng dụng Streamlit
├── core/                  phần lõi, không phụ thuộc giao diện
│   ├── config.py          kênh đo, dải đo, ngưỡng và tham số chung
│   ├── simulator.py       mô phỏng vận hành bình thường của bơm
│   ├── faults.py          17 loại sự cố, kiểm tra giới hạn, bộ chèn sự cố
│   ├── preprocessing.py   chuẩn hóa và cắt cửa sổ trượt
│   ├── detectors.py       năm bộ phát hiện, đặt ngưỡng, lưu và nạp mô hình
│   ├── training.py        huấn luyện bộ mô hình cho ứng dụng
│   ├── evaluation.py      chỉ số cấp cửa sổ, cấp sự kiện, độ trễ, báo giả
│   ├── experiment.py      thí nghiệm nhiều seed và kiểm định thống kê
│   ├── session.py         phiên giám sát thời gian thực
│   └── reports.py         xuất CSV, Excel, PNG
├── ui/                    giao diện Streamlit (6 tab, đồ họa SVG tự vẽ)
├── analysis/              phân tích bổ sung: độ nhạy, ngưỡng cố định
├── tests/                 kiểm thử phần lõi và kiểm thử giao diện
├── artifacts/bundle/      mô hình đã huấn luyện
├── results/               kết quả thí nghiệm (JSON)
├── assets/                logo
└── docs/images/           hình minh họa trong README
```

## Hạn chế

- Toàn bộ dữ liệu là **dữ liệu mô phỏng** do nhóm thiết kế; kết quả chưa được kiểm chứng trên dữ liệu vận hành thực.
- Autoencoder không đạt F1 cao nhất; ưu điểm chính là tỷ lệ báo giả thấp và không cần nhãn sự cố.
- Sự cố cảm biến phản hồi chậm hầu như chưa được phát hiện.
- Mỗi loại sự cố chỉ được kiểm thử năm lần, nên khoảng tin cậy còn rộng.

## Nhóm thực hiện

- Đinh Đức Anh
- Nguyễn Văn Tú
- Lê Thị Linh
- Nguyễn Thị Hà

Giảng viên: TS. Nguyễn Thị Khánh Tiên · Học phần Trí tuệ nhân tạo nâng cao · Viện Công nghệ Thông tin, Điện, Điện tử, Trường Đại học Giao thông vận tải TP. Hồ Chí Minh.
