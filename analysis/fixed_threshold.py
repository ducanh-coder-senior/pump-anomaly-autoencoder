"""So sánh với ngưỡng cố định kiểu SCADA (không học gì cả) trên đúng dữ liệu của thí nghiệm chính.

Quy tắc: một cửa sổ bị cảnh báo nếu trong cửa sổ có kênh nào vượt NGƯỠNG CAO của kênh đó (ngưỡng vàng hoặc ngưỡng đỏ
mặc định trong core/config.py, đúng giá trị hiển thị trên giao diện). Cảnh báo cũng phải qua quy tắc xác nhận 3 cửa sổ
như các phương pháp khác. Lưu ý ngưỡng mặc định chỉ có phía CAO (như phần lớn cấu hình SCADA), nên sự cố làm tín hiệu
GIẢM (áp suất tụt, mức bể giảm, mất tín hiệu) không bị bắt.
Dùng cùng 5 seed, cùng lịch sự cố, cùng cách tính chỉ số của core/experiment.py.
Kết quả lưu ở results/fixed_threshold.json (mục 4.2 của báo cáo).

Chạy (ở thư mục gốc của kho mã):  python -m analysis.fixed_threshold
"""

from __future__ import annotations

import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from analysis.sensitivity import evaluate, summarize
from core.config import ALARM_CONFIRM, CHANNELS, DEFAULT_DAYS, RESULT_DIR, SAMPLES_PER_DAY, TRAIN_FRAC, VAL_FRAC, WINDOW
from core.evaluation import confirm_alarm, event_results
from core.faults import build_test_schedule, inject
from core.preprocessing import make_windows
from core.simulator import channel_reference, simulate_normal

SEEDS = (1, 2, 3, 4, 5)


def main():
    rows = {"vang": [], "do": []}
    per_fault = {}  # loại sự cố -> số lần phát hiện bằng ngưỡng vàng (trên 5 seed)
    for seed in SEEDS:
        n = DEFAULT_DAYS * SAMPLES_PER_DAY
        train_end, val_end = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
        X_clean = simulate_normal(n, seed)
        ref = channel_reference(X_clean[:train_end])
        rng = np.random.default_rng(seed + 1000)
        schedule = build_test_schedule(rng, val_end + WINDOW, n)
        X, labels, events = inject(X_clean, schedule, ref, seed=seed + 2000)
        _, y, end = make_windows(X, WINDOW, labels)  # chỉ cần nhãn và chỉ số cuối cửa sổ
        te = end >= val_end
        y_te, end_te = y[te], end[te]
        for key, attr in (("vang", "warn"), ("do", "alarm")):
            thr = np.array([getattr(c, attr) for c in CHANNELS])
            ratio = (X / thr).max(axis=1)  # mức vượt ngưỡng lớn nhất trong các kênh tại từng mẫu
            win_max = sliding_window_view(ratio, WINDOW).max(
                axis=1
            )  # lớn nhất trong cửa sổ, ứng với end = WINDOW-1..n-1
            s = np.full(n, np.nan)
            s[WINDOW - 1 :] = win_max
            rows[key].append(evaluate(s[end_te], y_te, end_te, 1.0, ALARM_CONFIRM, events, WINDOW))
            if key == "vang":
                pred = confirm_alarm(s[end_te] > 1.0, ALARM_CONFIRM)
                for e in event_results(events, end_te, pred, WINDOW):
                    per_fault[e["fault_id"]] = per_fault.get(e["fault_id"], 0) + int(e["detected"])
    res = {
        "seeds": list(SEEDS),
        "vang": summarize(rows["vang"]),
        "do": summarize(rows["do"]),
        "nguong": {c.tag: {"vang": c.warn, "do": c.alarm} for c in CHANNELS},
        "theo_loai_vang": per_fault,
    }
    (RESULT_DIR / "fixed_threshold.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in sorted(per_fault.items()) if v})
    for k in ("vang", "do"):
        r = res[k]
        print(
            k,
            f"P={r['precision']['mean']:.3f} R={r['recall']['mean']:.3f} F1={r['f1']['mean']:.3f} FPR={r['fpr']['mean']:.4f} "
            f"det={r['det']}/{r['n_real']} FA={r['fa']}/{r['n_norm']} runs={r['runs']['mean']:.2f} lat={r['lat_median']}",
        )


if __name__ == "__main__":
    main()
