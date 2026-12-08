"""Mô phỏng vận hành BÌNH THƯỜNG của bơm xuất P-101.

Mô hình đơn giản nhưng có tính vật lý:
  - Tải bơm (load) đổi theo các chế độ vận hành kéo dài vài giờ.
  - Áp suất xả và dòng điện tỉ lệ với tải.
  - Nhiệt độ ổ trục = nhiệt độ môi trường + phần nhiệt do tải, có quán tính nhiệt.
  - Mức bể đệm dao động theo chu kỳ nạp/xả và giảm nhẹ khi tải tăng.
Các kênh vì thế có tương quan với nhau, đây là thông tin mà Autoencoder đa biến
có thể học được còn ngưỡng đơn biến thì không.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, lfiltic

from .config import CH, SAMPLE_SECONDS, SAMPLES_PER_HOUR

LOAD_LEVELS = (0.70, 0.85, 1.00)  # các chế độ tải bình thường

# Mức thay đổi của từng kênh khi tải thay đổi 1 đơn vị (đã tính cả liên kết giữa các kênh):
#   dòng điện:  II = 14 + 17 * tải
#   mức bể:     LT giảm 6 % khi tải tăng 0,15  ->  -40 mỗi đơn vị
#   áp suất:    PT = 4,2 + 2,0 * tải + 0,02 * (LT - 60)  ->  2,0 + 0,02 * (-40) = 1,2 mỗi đơn vị
#   nhiệt độ:   TT thêm 10 * tải, qua quán tính nhiệt 30 phút
# Bộ chèn sự cố "đổi chế độ vận hành" dùng đúng các hệ số này để tín hiệu luôn nhất quán về vật lý.
LOAD_GAIN = {"PT": 1.2, "LT": -40.0, "II": 17.0, "TT": 10.0}


def lag(x: np.ndarray, tau_seconds: float) -> np.ndarray:
    """Bộ lọc quán tính bậc nhất (làm trễ và làm mượt tín hiệu)."""
    a = min(1.0, SAMPLE_SECONDS / max(tau_seconds, 1e-9))
    b, den = [a], [1.0, -(1.0 - a)]
    zi = lfiltic(b, den, y=[float(x[0])])
    return lfilter(b, den, x, zi=zi)[0]


def _ar1(rng, n, phi, sigma):
    """Nhiễu AR(1): biến thiên chậm, quay về trung bình 0."""
    return lfilter([1.0], [1.0, -phi], rng.normal(0.0, sigma, n))


def regime_load(n: int, rng) -> np.ndarray:
    """Tải theo từng chế độ vận hành (hằng số từng đoạn dài 3-9 giờ), chưa làm mượt."""
    load = np.empty(n)
    i, prev = 0, -1
    while i < n:
        choices = [k for k in range(len(LOAD_LEVELS)) if k != prev]
        prev = int(rng.choice(choices))
        length = int(rng.uniform(3, 9) * SAMPLES_PER_HOUR)
        load[i : i + length] = LOAD_LEVELS[prev]
        i += length
    return load


def simulate_normal(n: int, seed: int, load_delta: np.ndarray | None = None) -> np.ndarray:
    """Sinh n mẫu bình thường cho 4 kênh [PT, TT, LT, II], shape (n, 4).

    load_delta (tùy chọn): mảng cộng thêm vào tải đã làm mượt, chỉ dùng để kiểm thử tính nhất quán
    vật lý của sự kiện "đổi chế độ vận hành". Cùng seed thì nhiễu giống hệt nhau."""
    rng = np.random.default_rng(seed)
    t_h = np.arange(n) * SAMPLE_SECONDS / 3600.0

    load = lag(regime_load(n, rng), tau_seconds=12 * 60)  # tải đã làm mượt
    if load_delta is not None:
        load = load + load_delta
    ambient = 28.0 + 4.0 * np.sin(2 * np.pi * (t_h - 14.0) / 24.0) + _ar1(rng, n, 0.9995, 0.01)

    # mức bể: chu kỳ nạp/xả + giảm nhẹ khi tải cao
    phi1, phi2 = rng.uniform(0, 2 * np.pi, 2)
    level = (
        60.0
        + 9.0 * np.sin(2 * np.pi * t_h / 5.5 + phi1)
        + 3.5 * np.sin(2 * np.pi * t_h / 1.7 + phi2)
        - 6.0 * (load - 0.85) / 0.15
        + _ar1(rng, n, 0.995, 0.04)
        + rng.normal(0, CH["LT"].noise, n)
    )

    pressure = 4.2 + 2.0 * load + 0.02 * (level - 60.0) + _ar1(rng, n, 0.98, 0.01) + rng.normal(0, CH["PT"].noise, n)
    current = 14.0 + 17.0 * load + _ar1(rng, n, 0.97, 0.03) + rng.normal(0, CH["II"].noise, n)
    temperature = lag(ambient + 8.0 + 10.0 * load, tau_seconds=30 * 60) + rng.normal(0, CH["TT"].noise, n)

    return np.column_stack([pressure, temperature, level, current])


def channel_reference(X: np.ndarray) -> dict:
    """Thống kê tham chiếu của dữ liệu bình thường, dùng để đặt độ lớn sự cố cảm biến."""
    return {
        "mean": X.mean(axis=0),
        "std": X.std(axis=0),
        "span": np.array([CH[k].span for k in CH]),
    }
