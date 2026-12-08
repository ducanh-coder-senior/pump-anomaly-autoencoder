"""Thí nghiệm so sánh các phương pháp: nhiều seed, tổng hợp và kiểm định thống kê.

Mỗi seed:
  1. Sinh 14 ngày dữ liệu bình thường.
  2. Chèn đúng 1 lần mỗi loại trong 17 loại sự cố vào 30% cuối (kiểm thử).
  3. Huấn luyện chỉ trên 60% đầu (bình thường), đặt ngưỡng trên 10% kế tiếp (bình thường).
  4. Chấm điểm vùng kiểm thử, tính chỉ số cấp cửa sổ, cấp sự kiện, độ trễ, báo giả, chỉ ra kênh.
Chạy:  python -m core.experiment            (5 seed, đầy đủ, vài phút)
       python -m core.experiment --fast      (thử nhanh)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats as sps

from .config import (
    ALARM_CONFIRM,
    DEFAULT_DAYS,
    MODEL_LABELS,
    MODEL_ORDER,
    RESULT_DIR,
    SAMPLES_PER_DAY,
    THRESHOLD_PCT,
    TRAIN_FRAC,
    VAL_FRAC,
    WINDOW,
)
from .evaluation import confirm_alarm, event_results, false_alarm_runs_per_day, roc_points, window_metrics
from .faults import FAULT_BY_ID, FAULT_IDS, build_test_schedule, inject
from .preprocessing import make_windows
from .simulator import channel_reference, simulate_normal
from .training import fit_bundle

DEFAULT_SEEDS = (1, 2, 3, 4, 5)
RESULT_FILE = RESULT_DIR / "experiment.json"


def _clean(o):
    """Chuyển numpy/NaN sang kiểu JSON hợp lệ."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def run_seed(seed: int, days: int = DEFAULT_DAYS, fast: bool = False, pct: float = THRESHOLD_PCT) -> dict:
    n = days * SAMPLES_PER_DAY
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    X_clean = simulate_normal(n, seed)
    ref = channel_reference(X_clean[:train_end])
    rng = np.random.default_rng(seed + 1000)
    schedule = build_test_schedule(rng, val_end + WINDOW, n)
    X, labels, events = inject(X_clean, schedule, ref, seed=seed + 2000)

    bundle, fit_s = fit_bundle(X[:train_end], X[train_end:val_end], seed, fast, pct=pct)

    W, y, end = make_windows(bundle.scale(X), bundle.window, labels)
    te = end >= val_end
    W_te, y_te, end_te = W[te], y[te], end[te]

    methods = {}
    for name in MODEL_ORDER:
        det = bundle.detectors[name]
        t0 = time.perf_counter()
        s = det.score(W_te)
        inf_s = time.perf_counter() - t0
        thr = bundle.stats[name]["thr"]
        pred = confirm_alarm(s > thr, ALARM_CONFIRM)  # cảnh báo thật sự phát ra (giống ứng dụng)

        attr = None
        ch = det.channel_scores(W_te)
        if ch is not None:
            if name in bundle.ch_ref:
                ch = ch / bundle.ch_ref[name]
            attr = np.full((n, ch.shape[1]), np.nan)
            attr[end_te] = ch

        methods[name] = {
            "metrics": window_metrics(y_te, s, pred),
            "events": event_results(events, end_te, pred, bundle.window, attr),
            "roc": roc_points(y_te, s),
            "false_runs_per_day": false_alarm_runs_per_day(y_te, pred, len(y_te)),
            "threshold": thr,
            "fit_seconds": fit_s.get(name),
            "inference_seconds": round(inf_s, 3),
        }

    return {
        "seed": seed,
        "events": events,
        "methods": methods,
        "n_test_windows": int(len(y_te)),
        "n_anomalous_windows": int(y_te.sum()),
        "loss": {
            "autoencoder": bundle.detectors["autoencoder"].loss_history,
            "lstm_autoencoder": bundle.detectors["lstm_autoencoder"].loss_history,
        },
    }


# ---------------------------------------------------------------- tổng hợp
def _mean_std(vals):
    a = np.array([v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if len(a) == 0:
        return {"mean": None, "std": None, "values": []}
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "values": [float(v) for v in a],
    }


def _mcnemar(a_hits, b_hits):
    """McNemar chính xác (hai phía) cho hai phương pháp trên cùng tập sự kiện."""
    a, b = np.array(a_hits, bool), np.array(b_hits, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(sps.binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return {"only_ref": only_a, "only_other": only_b, "p": p}


def aggregate(per_seed: list[dict], days: int, fast: bool, pct: float) -> dict:
    methods = {}
    for name in MODEL_ORDER:
        recs = [r["methods"][name] for r in per_seed]
        real = [[e for e in rec["events"] if e["is_fault"]] for rec in recs]
        normal = [[e for e in rec["events"] if not e["is_fault"]] for rec in recs]
        lat = [e["latency_min"] for ev in real for e in ev if e["detected"] and e["latency_min"] is not None]
        att = [e["attribution_ok"] for ev in real for e in ev if e["attribution_ok"] is not None]
        methods[name] = {
            "label": MODEL_LABELS[name],
            "metrics": {
                k: _mean_std([r["metrics"][k] for r in recs]) for k in ("precision", "recall", "f1", "auc", "fpr")
            },
            "event_detection": {
                "detected": int(sum(e["detected"] for ev in real for e in ev)),
                "total": int(sum(len(ev) for ev in real)),
                "per_seed_rate": [sum(e["detected"] for e in ev) / max(1, len(ev)) for ev in real],
            },
            "normal_false_alarm": {
                "flagged": int(sum(e["detected"] for ev in normal for e in ev)),
                "total": int(sum(len(ev) for ev in normal)),
            },
            "latency_min": {
                "median": float(np.median(lat)) if lat else None,
                "p90": float(np.percentile(lat, 90)) if lat else None,
                "max": float(np.max(lat)) if lat else None,
                "n": len(lat),
            },
            "false_runs_per_day": _mean_std([r["false_runs_per_day"] for r in recs]),
            "attribution": ({"correct": int(sum(att)), "total": len(att)} if att else None),
            "fit_seconds": _mean_std([r["fit_seconds"] for r in recs])["mean"],
            "inference_seconds": _mean_std([r["inference_seconds"] for r in recs])["mean"],
            "roc": {"fpr": recs[0]["roc"]["fpr"], "tpr": np.mean([r["roc"]["tpr"] for r in recs], axis=0).tolist()},
        }

    # ma trận: loại sự cố x phương pháp (tỷ lệ phát hiện qua các seed)
    fault_matrix = {}
    for fid in FAULT_IDS:
        spec = FAULT_BY_ID[fid]
        row = {"name": spec.name, "group": spec.group, "is_fault": spec.is_fault, "rates": {}}
        for name in MODEL_ORDER:
            hits = [e["detected"] for rec in per_seed for e in rec["methods"][name]["events"] if e["fault_id"] == fid]
            row["rates"][name] = float(np.mean(hits)) if hits else None
            row["n"] = len(hits)
        fault_matrix[fid] = row

    # theo kênh đo (chỉ sự cố thật, gom theo kênh chính/kênh bị lỗi)
    channel_table = {}
    for ck in ("PT", "TT", "LT", "II"):
        entry = {"rates": {}, "n": 0}
        for name in MODEL_ORDER:
            hits = [
                e["detected"]
                for rec in per_seed
                for e in rec["methods"][name]["events"]
                if e["is_fault"] and e["channel_key"] == ck
            ]
            entry["rates"][name] = float(np.mean(hits)) if hits else None
            entry["n"] = len(hits)
        channel_table[ck] = entry

    # kiểm định thống kê: tham chiếu = Autoencoder
    ref = "autoencoder"
    ref_hits = [e["detected"] for rec in per_seed for e in rec["methods"][ref]["events"] if e["is_fault"]]
    ref_f1 = [r["methods"][ref]["metrics"]["f1"] for r in per_seed]
    tests = []
    for name in MODEL_ORDER:
        if name == ref:
            continue
        o_hits = [e["detected"] for rec in per_seed for e in rec["methods"][name]["events"] if e["is_fault"]]
        o_f1 = [r["methods"][name]["metrics"]["f1"] for r in per_seed]
        diff = float(np.mean(np.array(ref_f1) - np.array(o_f1)))
        try:
            wp = float(sps.wilcoxon(ref_f1, o_f1).pvalue) if len(per_seed) >= 5 else None
        except ValueError:
            wp = None
        tests.append({"other": name, "delta_f1": diff, "wilcoxon_p_f1": wp, "mcnemar": _mcnemar(ref_hits, o_hits)})

    first = per_seed[0]
    return {
        "params": {
            "days": days,
            "seeds": [r["seed"] for r in per_seed],
            "window": WINDOW,
            "threshold_pct": pct,
            "confirm": ALARM_CONFIRM,
            "fast": fast,
            "reference": ref,
            "events_per_seed": len(first["events"]),
            "test_windows": first["n_test_windows"],
            "anomalous_windows": first["n_anomalous_windows"],
        },
        "methods": methods,
        "fault_matrix": fault_matrix,
        "channel_table": channel_table,
        "tests": tests,
        "loss": first["loss"],
        "events_seed0": first["events"],
    }


def run_experiment(
    seeds=DEFAULT_SEEDS, days: int = DEFAULT_DAYS, fast: bool = False, pct: float = THRESHOLD_PCT, progress=None
) -> dict:
    per_seed = []
    for i, sd in enumerate(seeds):
        if progress:
            progress(i, len(seeds), f"Đang chạy seed {sd} ({i + 1}/{len(seeds)})")
        per_seed.append(run_seed(sd, days, fast, pct))
    if progress:
        progress(len(seeds), len(seeds), "Đang tổng hợp kết quả")
    return _clean(aggregate(per_seed, days, fast, pct))


def save_results(res: dict, path: Path = RESULT_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_results(path: Path = RESULT_FILE) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=str, default=str(RESULT_FILE))
    a = ap.parse_args()
    t0 = time.perf_counter()
    res = run_experiment(
        seeds=tuple(range(1, a.seeds + 1)),
        days=a.days,
        fast=a.fast,
        progress=lambda i, n, m: print(f"[{i}/{n}] {m}", flush=True),
    )
    save_results(res, Path(a.out))
    print(f"Xong trong {time.perf_counter() - t0:.0f} giây. Đã lưu: {a.out}")
    for name, m in res["methods"].items():
        mt = m["metrics"]
        print(
            f"{name:18s} P={mt['precision']['mean']:.3f} R={mt['recall']['mean']:.3f} "
            f"F1={mt['f1']['mean']:.3f} AUC={mt['auc']['mean']:.3f} FPR={mt['fpr']['mean']:.4f} "
            f"events={m['event_detection']['detected']}/{m['event_detection']['total']}"
        )


if __name__ == "__main__":
    main()
