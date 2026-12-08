"""Chỉ số đánh giá: cấp cửa sổ, cấp sự kiện, độ trễ, báo giả, chỉ ra kênh nghi ngờ."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .config import IDX, SAMPLE_SECONDS, SAMPLES_PER_DAY, WINDOW


def confirm_alarm(flags: np.ndarray, k: int) -> np.ndarray:
    """Chỉ phát cảnh báo khi có k cửa sổ liên tiếp vượt ngưỡng (giống quy tắc chống nhiễu của ứng dụng).
    Cảnh báo bắt đầu tại cửa sổ thứ k của mỗi đợt, nên độ trễ tăng thêm k-1 mẫu."""
    f = np.asarray(flags).astype(int)
    if k <= 1:
        return f
    run = np.convolve(f, np.ones(k, dtype=int), mode="full")[: len(f)]
    return (run >= k).astype(int)


def window_metrics(y: np.ndarray, scores: np.ndarray, pred: np.ndarray) -> dict:
    """Chỉ số phân loại cấp cửa sổ (1 = cửa sổ chứa điểm bất thường thật)."""
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def roc_points(y: np.ndarray, scores: np.ndarray, n: int = 101) -> dict:
    """Đường ROC nội suy trên lưới FPR đều, gọn để lưu JSON."""
    fpr, tpr, _ = roc_curve(y, scores)
    grid = np.linspace(0.0, 1.0, n)
    return {"fpr": grid.tolist(), "tpr": np.interp(grid, fpr, tpr).tolist()}


def _runs(mask: np.ndarray) -> int:
    """Số đoạn liên tiếp các giá trị True."""
    m = np.concatenate([[0], mask.astype(int), [0]])
    return int((np.diff(m) == 1).sum())


def event_results(
    events: list[dict],
    end_idx: np.ndarray,
    pred: np.ndarray,
    window: int = WINDOW,
    attribution: np.ndarray | None = None,
) -> list[dict]:
    """Kết quả cho từng sự kiện.

    Một cửa sổ kết thúc tại e chồng lấn sự kiện [start, end) khi start <= e < end + window - 1.
    Phát hiện = có cửa sổ bị cảnh báo trong khoảng đó. Độ trễ = từ lúc bắt đầu đến cảnh báo đầu tiên (phút).
    Với sự kiện BÌNH THƯỜNG (đổi chế độ), 'detected' nghĩa là báo giả.
    attribution: (len(X), C) mức bất thường theo kênh, dùng để xem có chỉ đúng kênh bị tác động không.
    """
    out = []
    for ev in events:
        mask = (end_idx >= ev["start"]) & (end_idx < ev["end"] + window - 1)
        flagged = mask & (pred == 1)
        detected = bool(flagged.any())
        latency = None
        if detected:
            first_end = int(end_idx[flagged][0])
            latency = max(0, first_end - ev["start"]) * SAMPLE_SECONDS / 60.0
        attr_ok = None
        if detected and attribution is not None and ev["is_fault"]:
            idxs = end_idx[flagged]
            ch = np.nanmean(attribution[idxs], axis=0)
            attr_ok = bool(int(np.nanargmax(ch)) in [IDX[k] for k in ev["affected"]])
        out.append(
            {
                "id": ev["id"],
                "fault_id": ev["fault_id"],
                "is_fault": ev["is_fault"],
                "channel_key": ev["channel_key"],
                "detected": detected,
                "latency_min": latency,
                "attribution_ok": attr_ok,
            }
        )
    return out


def false_alarm_runs_per_day(y: np.ndarray, pred: np.ndarray, n_windows: int) -> float:
    """Số đợt báo giả liên tiếp (trên cửa sổ không chứa bất thường) trung bình mỗi ngày."""
    runs = _runs((pred == 1) & (y == 0))
    days = n_windows / SAMPLES_PER_DAY
    return runs / days if days > 0 else float("nan")
