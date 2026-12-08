"""Phân tích độ nhạy: ngưỡng phân vị, số cửa sổ xác nhận, độ dài cửa sổ, kích thước không gian ẩn.

Dùng lại ĐÚNG dữ liệu, lịch sự cố và quy trình của core/experiment.py (cùng 5 seed, cùng 14 ngày, cùng
60/10/30 %), chỉ đổi từng tham số một. Cấu hình gốc (phân vị 99,5; xác nhận 3 cửa sổ; cửa sổ 30; không gian ẩn 16)
phải tái hiện đúng kết quả Autoencoder trong results/experiment.json, đây là phép kiểm tra tính nhất quán.
Kết quả lưu ở results/sensitivity.json (mục 4.7 của báo cáo).

Chạy (ở thư mục gốc của kho mã):  python -m analysis.sensitivity     (khoảng 5–6 phút trên CPU)
"""

from __future__ import annotations

import json
import time

import numpy as np
from torch import nn

from core.config import (
    ALARM_CONFIRM,
    DEFAULT_DAYS,
    RESULT_DIR,
    SAMPLES_PER_DAY,
    THRESHOLD_PCT,
    TRAIN_FRAC,
    VAL_FRAC,
    WINDOW,
)
from core.detectors import AutoencoderDetector
from core.evaluation import confirm_alarm, event_results, false_alarm_runs_per_day, window_metrics
from core.faults import build_test_schedule, inject
from core.preprocessing import fit_scaler, make_windows, scale
from core.simulator import channel_reference, simulate_normal
from core.training import fit_bundle

SEEDS = (1, 2, 3, 4, 5)


class DenseAEVar(nn.Module):
    """Giống DenseAE của dự án nhưng cho đổi độ dài cửa sổ và số chiều không gian ẩn."""

    def __init__(self, window, n_features, hidden=64, latent=16):
        super().__init__()
        dim = window * n_features
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        b = x.shape[0]
        return self.net(x.reshape(b, -1)).reshape(x.shape)


class AEVar(AutoencoderDetector):
    def __init__(self, latent, **kw):
        super().__init__("dense", "autoencoder", **kw)
        self.latent = latent

    def _build(self, window, n_features):
        return DenseAEVar(window, n_features, latent=self.latent)


def make_data(seed):
    n = DEFAULT_DAYS * SAMPLES_PER_DAY
    train_end, val_end = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    X_clean = simulate_normal(n, seed)
    ref = channel_reference(X_clean[:train_end])
    rng = np.random.default_rng(seed + 1000)
    schedule = build_test_schedule(rng, val_end + WINDOW, n)
    X, labels, events = inject(X_clean, schedule, ref, seed=seed + 2000)
    return n, train_end, val_end, X, labels, events


def evaluate(s_te, y_te, end_te, thr, k, events, window):
    pred = confirm_alarm(s_te > thr, k)
    m = window_metrics(y_te, s_te, pred)
    ev = event_results(events, end_te, pred, window)
    real = [e for e in ev if e["is_fault"]]
    norm = [e for e in ev if not e["is_fault"]]
    lat = [e["latency_min"] for e in real if e["detected"] and e["latency_min"] is not None]
    return {
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "fpr": m["fpr"],
        "det": sum(e["detected"] for e in real),
        "n_real": len(real),
        "fa": sum(e["detected"] for e in norm),
        "n_norm": len(norm),
        "lat": [float(v) for v in lat],
        "runs": false_alarm_runs_per_day(y_te, pred, len(y_te)),
    }


def summarize(rows):
    """Gộp các seed: trung bình, độ lệch chuẩn, tổng số sự kiện."""
    out = {}
    for key in ("precision", "recall", "f1", "fpr", "runs"):
        a = np.array([r[key] for r in rows], float)
        out[key] = {"mean": float(a.mean()), "std": float(a.std(ddof=1))}
    lat = [v for r in rows for v in r["lat"]]  # gộp độ trễ của mọi sự cố qua các seed (giống Bảng kết quả chính)
    out["lat_median"] = float(np.median(lat)) if lat else None
    out["lat_p90"] = float(np.percentile(lat, 90)) if lat else None
    out["det"], out["n_real"] = int(sum(r["det"] for r in rows)), int(sum(r["n_real"] for r in rows))
    out["fa"], out["n_norm"] = int(sum(r["fa"] for r in rows)), int(sum(r["n_norm"] for r in rows))
    return out


def main():
    t0 = time.time()
    thr_rows = {}  # (mô hình, phân vị) -> danh sách theo seed
    conf_rows = {}  # (mô hình, k)
    win_rows = {}  # cửa sổ
    lat_rows = {}  # không gian ẩn
    checks = []
    for seed in SEEDS:
        n, train_end, val_end, X, labels, events = make_data(seed)
        # ---------- A, B: mô hình mặc định (cùng bundle với thí nghiệm chính)
        bundle, _ = fit_bundle(X[:train_end], X[train_end:val_end], seed, fast=False)
        W, y, end = make_windows(bundle.scale(X), bundle.window, labels)
        te = end >= val_end
        W_te, y_te, end_te = W[te], y[te], end[te]
        Wv, _, _ = make_windows(bundle.scale(X[train_end:val_end]), bundle.window)
        for name in ("autoencoder", "autoencoder_rule"):
            det = bundle.detectors[name]
            s_te, sv = det.score(W_te), det.score(Wv)
            for pct in (99.0, 99.5, 99.9):
                thr = float(np.percentile(sv, pct))
                thr_rows.setdefault((name, pct), []).append(
                    evaluate(s_te, y_te, end_te, thr, ALARM_CONFIRM, events, bundle.window)
                )
            thr = float(np.percentile(sv, THRESHOLD_PCT))
            for k in (1, 3, 5):
                conf_rows.setdefault((name, k), []).append(evaluate(s_te, y_te, end_te, thr, k, events, bundle.window))
        # ---------- C: độ dài cửa sổ; D: không gian ẩn (chỉ Autoencoder, huấn luyện lại)
        mean, std = fit_scaler(X[:train_end])
        Xs = scale(X, mean, std)
        for window, latent, store, key in [
            (15, 16, win_rows, 15),
            (30, 16, win_rows, 30),
            (60, 16, win_rows, 60),
            (30, 4, lat_rows, 4),
            (30, 8, lat_rows, 8),
            (30, 16, lat_rows, 16),
            (30, 32, lat_rows, 32),
        ]:
            Wtr, _, _ = make_windows(Xs[:train_end], window)
            Wtr = np.ascontiguousarray(Wtr[::3])
            Wva, _, _ = make_windows(Xs[train_end:val_end], window)
            Wall, yall, eall = make_windows(Xs, window, labels)
            mask = eall >= val_end
            ae = AEVar(latent, epochs=40, seed=seed).fit(Wtr)
            thr = float(np.percentile(ae.score(Wva), THRESHOLD_PCT))
            store.setdefault(key, []).append(
                evaluate(ae.score(Wall[mask]), yall[mask], eall[mask], thr, ALARM_CONFIRM, events, window)
            )
        print(f"seed {seed} xong ({time.time() - t0:.0f} s)", flush=True)

    res = {
        "seeds": list(SEEDS),
        "nguong": [{"model": k[0], "pct": k[1], **summarize(v)} for k, v in thr_rows.items()],
        "xac_nhan": [{"model": k[0], "k": k[1], **summarize(v)} for k, v in conf_rows.items()],
        "cua_so": [{"window": k, **summarize(v)} for k, v in win_rows.items()],
        "khong_gian_an": [{"latent": k, **summarize(v)} for k, v in lat_rows.items()],
    }
    # kiểm tra nhất quán với thí nghiệm chính (cấu hình gốc phải trùng)
    main_res = json.loads((RESULT_DIR / "experiment.json").read_text(encoding="utf-8"))["methods"]
    base = next(r for r in res["nguong"] if r["model"] == "autoencoder" and r["pct"] == 99.5)
    for m in ("precision", "recall", "f1", "fpr"):
        diff = abs(base[m]["mean"] - main_res["autoencoder"]["metrics"][m]["mean"])
        checks.append({"chi_so": m, "lech": diff})
    base2 = next(r for r in res["cua_so"] if r["window"] == 30)
    for m in ("precision", "recall", "f1", "fpr"):
        checks.append(
            {"chi_so": "cua_so30_" + m, "lech": abs(base2[m]["mean"] - main_res["autoencoder"]["metrics"][m]["mean"])}
        )
    res["kiem_tra_nhat_quan"] = checks
    (RESULT_DIR / "sensitivity.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("lệch so với thí nghiệm chính:", [(c["chi_so"], round(c["lech"], 8)) for c in checks])
    print(f"xong sau {time.time() - t0:.0f} giây")


if __name__ == "__main__":
    main()
