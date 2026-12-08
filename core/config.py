"""Cấu hình trung tâm của dự án (kịch bản bơm xuất P-101).

Mọi hằng số dùng chung nằm ở đây để backend và giao diện luôn thống nhất.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- thời gian
SAMPLE_SECONDS = 10  # 10 giây một mẫu
SAMPLES_PER_MIN = 60 // SAMPLE_SECONDS  # 6
SAMPLES_PER_HOUR = 3600 // SAMPLE_SECONDS  # 360
SAMPLES_PER_DAY = 86400 // SAMPLE_SECONDS  # 8640
DEFAULT_DAYS = 14

# --------------------------------------------------------- cửa sổ và chia dữ liệu
WINDOW = 30  # 30 mẫu = 5 phút
TRAIN_FRAC = 0.60  # huấn luyện (chỉ dữ liệu bình thường)
VAL_FRAC = 0.10  # validation bình thường, dùng để chọn ngưỡng
THRESHOLD_PCT = 99.5  # ngưỡng vàng = phân vị này của điểm bình thường trên validation
RED_FACTOR = 2.5  # ngưỡng đỏ = RED_FACTOR lần khoảng cách (ngưỡng vàng - trung vị)
ALARM_CONFIRM = 3  # cần vượt ngưỡng liên tiếp bấy nhiêu mẫu mới phát cảnh báo (chống xung nhiễu ngắn)
ALARM_CLEAR = 6  # cần dưới ngưỡng liên tiếp bấy nhiêu mẫu mới coi là hết cảnh báo

# ------------------------------------------------------------- đường dẫn
ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts"
RESULT_DIR = ROOT / "results"
ASSET_DIR = ROOT / "assets"


# ------------------------------------------------------------------ kênh đo
@dataclass(frozen=True)
class Channel:
    key: str  # khóa ngắn dùng trong code
    tag: str  # thẻ thiết bị theo ISA-5.1
    name: str  # tên tiếng Việt
    unit: str
    vmin: float  # dải đo của cảm biến
    vmax: float
    warn: float  # ngưỡng vàng mặc định (giá trị)
    alarm: float  # ngưỡng đỏ mặc định (giá trị)
    decimals: int
    warn_range: tuple  # giới hạn thanh kéo ngưỡng vàng
    alarm_range: tuple  # giới hạn thanh kéo ngưỡng đỏ
    noise: float  # độ lệch chuẩn nhiễu trắng của dữ liệu bình thường

    @property
    def span(self) -> float:
        return self.vmax - self.vmin


CHANNELS = (
    Channel("PT", "PT-101", "Áp suất xả", "bar", 0.0, 15.0, 6.8, 7.4, 2, (5.0, 7.5), (6.0, 8.0), 0.03),
    Channel("TT", "TT-101", "Nhiệt độ ổ trục", "°C", 0.0, 120.0, 60.0, 70.0, 1, (50.0, 90.0), (60.0, 110.0), 0.15),
    Channel("LT", "LT-101", "Mức bể đệm", "%", 0.0, 100.0, 85.0, 95.0, 1, (70.0, 95.0), (80.0, 100.0), 0.25),
    Channel("II", "II-101", "Dòng điện động cơ", "A", 0.0, 50.0, 36.0, 40.0, 1, (30.0, 45.0), (35.0, 50.0), 0.25),
)
KEYS = tuple(c.key for c in CHANNELS)
CH = {c.key: c for c in CHANNELS}
IDX = {c.key: i for i, c in enumerate(CHANNELS)}
N_CH = len(CHANNELS)

# ------------------------------------------------------------------ mô hình
MODEL_ORDER = ["zscore", "iforest", "autoencoder", "lstm_autoencoder", "autoencoder_rule"]
MODEL_LABELS = {
    "zscore": "Z-score 3σ (truyền thống)",
    "iforest": "Isolation Forest (học máy cổ điển)",
    "autoencoder": "Autoencoder Dense (đề tài chính)",
    "lstm_autoencoder": "LSTM-Autoencoder (AI thứ hai)",
    "autoencoder_rule": "Autoencoder + luật kẹt (đề xuất cải tiến)",
}
MODEL_SHORT = {
    "zscore": "Z-score",
    "iforest": "IForest",
    "autoencoder": "AE",
    "lstm_autoencoder": "LSTM-AE",
    "autoencoder_rule": "AE+Luật",
}
DEFAULT_MODEL = "autoencoder"
