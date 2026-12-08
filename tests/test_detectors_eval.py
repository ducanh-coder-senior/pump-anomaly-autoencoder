"""Kiểm thử bộ phát hiện, bundle lưu/nạp và các hàm đánh giá."""

import numpy as np
import pytest

from core.config import IDX, MODEL_ORDER, SAMPLES_PER_DAY, WINDOW
from core.detectors import DetectorBundle, FrozenRule
from core.evaluation import event_results, false_alarm_runs_per_day, window_metrics
from core.faults import FaultRequest, inject
from core.preprocessing import make_windows
from core.simulator import channel_reference, simulate_normal


def test_make_windows_shapes_and_labels():
    Xs = np.arange(20, dtype=float).reshape(10, 2)
    labels = np.zeros(10, dtype=int)
    labels[7] = 1
    W, y, end = make_windows(Xs, 4, labels)
    assert W.shape == (7, 4, 2) and end[0] == 3 and end[-1] == 9
    assert y.tolist() == [0, 0, 0, 0, 1, 1, 1]  # các cửa sổ kết thúc tại 7, 8, 9 chứa điểm 7


def test_bundle_has_five_detectors_and_thresholds(fast_bundle):
    assert list(fast_bundle.detectors) == MODEL_ORDER
    for name in MODEL_ORDER:
        st = fast_bundle.stats[name]
        assert st["med"] < st["thr"] < st["red"]


def test_scores_shape_nan_prefix_and_no_label_input(fast_bundle):
    X = simulate_normal(2000, 21)
    sc = fast_bundle.score_all(X)
    for s in sc.values():
        assert s.shape == (2000,)
        assert np.isnan(s[: WINDOW - 1]).all() and np.isfinite(s[WINDOW - 1 :]).all()


def test_false_alarm_rate_low_on_fresh_normal_data(fast_bundle):
    X = simulate_normal(3 * SAMPLES_PER_DAY, 33)
    for name in MODEL_ORDER:
        s = fast_bundle.score_all(X, [name])[name][WINDOW - 1 :]
        rate = (s > fast_bundle.stats[name]["thr"]).mean()
        assert rate < 0.12, (name, rate)  # ngưỡng đặt ở phân vị 99.5%, cho phép lệch do dữ liệu mới


def test_autoencoder_flags_valve_blockage_more_than_normal(fast_bundle):
    X = simulate_normal(3 * SAMPLES_PER_DAY, 34)
    ref = channel_reference(X)
    Xf, labels, _ = inject(X, [FaultRequest("valve_blockage", 9000, 600, 1.0)], ref)
    s = fast_bundle.score_all(Xf, ["autoencoder"])["autoencoder"]
    thr = fast_bundle.stats["autoencoder"]["thr"]
    assert (s[9100:9600] > thr).mean() > 0.9
    assert (s[2000:8000] > thr).mean() < 0.12


def test_frozen_rule_flags_stuck_but_not_normal(fast_bundle):
    X = simulate_normal(2 * SAMPLES_PER_DAY, 35)
    ref = channel_reference(X)
    Xf, _, _ = inject(X, [FaultRequest("sensor_stuck", 6000, 600, 1.0, "LT")], ref)
    s = fast_bundle.score_all(Xf, ["autoencoder_rule"])["autoencoder_rule"]
    thr = fast_bundle.stats["autoencoder_rule"]["thr"]
    assert (s[6100:6600] > thr).all()  # luật bắt được cảm biến kẹt
    assert (s[WINDOW:5900] > thr).mean() < 0.12
    rule = FrozenRule().fit(make_windows(fast_bundle.scale(X), WINDOW)[0])
    assert rule.score(make_windows(fast_bundle.scale(X), WINDOW)[0]).max() == 0.0


def test_channel_attribution_points_to_faulty_channel(fast_bundle):
    X = simulate_normal(3 * SAMPLES_PER_DAY, 36)
    ref = channel_reference(X)
    Xf, _, _ = inject(X, [FaultRequest("sensor_offset", 9000, 600, 1.0, "TT", 1)], ref)
    attr = fast_bundle.channel_attribution("autoencoder", Xf)
    assert int(np.nanargmax(attr[9200:9600].mean(axis=0))) == IDX["TT"]


def test_bundle_save_load_roundtrip(fast_bundle, tmp_path):
    fast_bundle.save(tmp_path)
    loaded = DetectorBundle.load(tmp_path)
    X = simulate_normal(1500, 37)
    a, b = fast_bundle.score_all(X), loaded.score_all(X)
    for name in MODEL_ORDER:
        assert np.allclose(a[name], b[name], equal_nan=True, atol=1e-5), name
    assert loaded.stats == fast_bundle.stats


def test_window_metrics_values():
    y = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.3])
    pred = (scores > 0.5).astype(int)
    m = window_metrics(y, scores, pred)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert 0.0 <= m["auc"] <= 1.0


def test_event_results_detection_latency_and_normal_events():
    end_idx = np.arange(29, 1000)
    pred = np.zeros(len(end_idx), dtype=int)
    pred[(end_idx >= 130) & (end_idx <= 140)] = 1  # cảnh báo sau khi sự cố bắt đầu 30 mẫu
    events = [
        {
            "id": "A",
            "fault_id": "x",
            "is_fault": True,
            "channel_key": "PT",
            "affected": ["PT"],
            "start": 100,
            "end": 200,
        },
        {
            "id": "B",
            "fault_id": "y",
            "is_fault": True,
            "channel_key": "TT",
            "affected": ["TT"],
            "start": 500,
            "end": 600,
        },
        {
            "id": "N",
            "fault_id": "regime_change",
            "is_fault": False,
            "channel_key": None,
            "affected": [],
            "start": 800,
            "end": 900,
        },
    ]
    res = {r["id"]: r for r in event_results(events, end_idx, pred)}
    assert res["A"]["detected"] and res["A"]["latency_min"] == pytest.approx(30 * 10 / 60)
    assert not res["B"]["detected"] and res["B"]["latency_min"] is None
    assert not res["N"]["detected"]


def test_confirm_alarm_requires_consecutive_windows():
    from core.evaluation import confirm_alarm

    flags = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 1])
    assert confirm_alarm(flags, 1).tolist() == flags.tolist()
    assert confirm_alarm(flags, 3).tolist() == [
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        0,
        0,
    ]  # chỉ đợt dài >= 3 mới báo, từ cửa sổ thứ 3
    assert confirm_alarm(np.zeros(5), 3).tolist() == [0] * 5


def test_false_alarm_runs_per_day():
    y = np.zeros(SAMPLES_PER_DAY * 2, dtype=int)
    pred = np.zeros_like(y)
    pred[100:110] = 1
    pred[5000:5003] = 1
    assert false_alarm_runs_per_day(y, pred, len(y)) == pytest.approx(1.0)
