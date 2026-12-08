"""Huấn luyện bundle: chuẩn hóa + cắt cửa sổ + huấn luyện 5 bộ phát hiện + hiệu chuẩn ngưỡng."""

from __future__ import annotations

import numpy as np

from .config import ARTIFACT_DIR, DEFAULT_DAYS, SAMPLES_PER_DAY, THRESHOLD_PCT, TRAIN_FRAC, VAL_FRAC, WINDOW
from .detectors import DetectorBundle, build_detectors, fit_and_calibrate
from .preprocessing import fit_scaler, make_windows, scale
from .simulator import simulate_normal


def fit_bundle(
    X_train: np.ndarray,
    X_val: np.ndarray,
    seed: int,
    fast: bool = False,
    window: int = WINDOW,
    pct: float = THRESHOLD_PCT,
):
    """Huấn luyện toàn bộ bộ phát hiện chỉ từ dữ liệu bình thường.

    X_train: dữ liệu bình thường để học. X_val: dữ liệu bình thường riêng để đặt ngưỡng.
    Trả về (bundle, fit_seconds).
    """
    mean, std = fit_scaler(X_train)
    W_train, _, _ = make_windows(scale(X_train, mean, std), window)
    W_val, _, _ = make_windows(scale(X_val, mean, std), window)
    stride = 6 if fast else 3  # lấy thưa cửa sổ huấn luyện để nhanh hơn, vẫn đủ đa dạng
    W_train = np.ascontiguousarray(W_train[::stride])

    detectors = build_detectors(seed, fast=fast)
    stats, ch_ref, fit_s = fit_and_calibrate(detectors, W_train, W_val, pct)
    return DetectorBundle(window, mean, std, detectors, stats, ch_ref), fit_s


def train_default_bundle(seed: int = 7, days: int = DEFAULT_DAYS, fast: bool = False, save_to=ARTIFACT_DIR / "bundle"):
    """Huấn luyện bundle mặc định cho giao diện và lưu ra đĩa."""
    n = days * SAMPLES_PER_DAY
    X = simulate_normal(n, seed)
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))
    bundle, fit_s = fit_bundle(X[:train_end], X[train_end:val_end], seed, fast)
    if save_to is not None:
        bundle.save(save_to)
    return bundle, fit_s


def load_or_train_bundle(path=ARTIFACT_DIR / "bundle", fast: bool = False) -> DetectorBundle:
    """Nạp bundle đã lưu; nếu chưa có thì huấn luyện mới (mất khoảng 1-2 phút)."""
    if (path / "meta.json").exists():
        return DetectorBundle.load(path)
    bundle, _ = train_default_bundle(fast=fast, save_to=path)
    return bundle


if __name__ == "__main__":
    b, secs = train_default_bundle()
    print("Đã huấn luyện và lưu bundle. Thời gian (giây):", secs)
