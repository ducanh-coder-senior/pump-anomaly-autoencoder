"""Tiền xử lý: chuẩn hóa theo thống kê huấn luyện và cắt cửa sổ trượt."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def fit_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trung bình và độ lệch chuẩn từng kênh, chỉ tính trên dữ liệu huấn luyện (tránh rò rỉ)."""
    return X_train.mean(axis=0), X_train.std(axis=0) + 1e-9


def scale(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def make_windows(Xs: np.ndarray, window: int, labels: np.ndarray | None = None):
    """Cắt cửa sổ trượt bước 1.

    Trả về (W, y, end):
      W    (N, window, C) các cửa sổ
      y    (N,) nhãn cửa sổ: 1 nếu cửa sổ chứa ít nhất một điểm bất thường (None nếu không có labels)
      end  (N,) chỉ số mẫu CUỐI của từng cửa sổ
    """
    W = sliding_window_view(Xs, window_shape=window, axis=0)  # (N, C, window)
    W = np.ascontiguousarray(np.transpose(W, (0, 2, 1)))  # (N, window, C)
    end = np.arange(window - 1, len(Xs))
    y = None
    if labels is not None:
        cs = np.concatenate([[0], np.cumsum(labels)])
        y = ((cs[end + 1] - cs[end - window + 1]) > 0).astype(np.int64)
    return W, y, end
