"""Kiểm thử mô phỏng và 17 loại sự cố: mỗi loại phải tạo đúng dấu hiệu đã mô tả."""

import numpy as np
import pytest

from core.config import CH, IDX, KEYS, SAMPLES_PER_DAY, SAMPLES_PER_MIN
from core.faults import (
    FAULT_BY_ID,
    FAULT_IDS,
    FAULTS,
    FaultRequest,
    build_test_schedule,
    inject,
    make_request,
    validate_request,
)
from core.simulator import simulate_normal

START = 4000
DUR = 300  # 50 phút


def run(clean, fid, sev=1.0, channel=None, sign=1, dur=None):
    X, ref = clean
    spec = FAULT_BY_ID[fid]
    lo, hi = spec.dur_min * SAMPLES_PER_MIN, spec.dur_max * SAMPLES_PER_MIN
    d = dur or min(max(DUR, lo), hi)
    req = FaultRequest(fid, START, d, sev, channel or ("PT" if spec.sensor else None), sign)
    Xf, labels, events = inject(X, [req], ref, seed=1)
    return X, Xf, labels, events, START, START + d


def test_simulator_shape_range_and_determinism():
    a = simulate_normal(SAMPLES_PER_DAY, 3)
    b = simulate_normal(SAMPLES_PER_DAY, 3)
    c = simulate_normal(SAMPLES_PER_DAY, 4)
    assert a.shape == (SAMPLES_PER_DAY, 4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    for k in KEYS:
        col = a[:, IDX[k]]
        assert CH[k].vmin < col.min() and col.max() < CH[k].warn  # bình thường: dưới ngưỡng vàng


def test_normal_channels_correlated():
    X = simulate_normal(2 * SAMPLES_PER_DAY, 8)
    assert np.corrcoef(X[:, IDX["PT"]], X[:, IDX["II"]])[0, 1] > 0.4  # áp suất bám dòng điện qua tải


def test_catalog_has_17_types():
    assert len(FAULTS) == 17
    assert sum(f.is_fault for f in FAULTS) == 16
    assert sum(f.group == "Thiết bị" for f in FAULTS) == 8
    assert sum(f.group == "Cảm biến" for f in FAULTS) == 8


@pytest.mark.parametrize("fid", FAULT_IDS)
def test_labels_match_fault_type(clean, fid):
    X, Xf, labels, events, s, e = run(clean, fid)
    if FAULT_BY_ID[fid].is_fault:
        assert labels[s:e].all() and labels.sum() == e - s
    else:
        assert labels.sum() == 0  # đổi chế độ vận hành KHÔNG phải sự cố
    assert events[0]["fault_id"] == fid and events[0]["is_fault"] == FAULT_BY_ID[fid].is_fault
    assert np.array_equal(X[:s], Xf[:s])  # trước sự cố không đổi


def test_cavitation_pressure_oscillation(clean):
    X, Xf, _, _, s, e = run(clean, "cavitation")
    seg = slice(s + 100, e)
    assert Xf[seg, IDX["PT"]].std() > 4 * X[seg, IDX["PT"]].std()
    assert Xf[seg, IDX["PT"]].mean() < X[seg, IDX["PT"]].mean() - 0.3


def test_bearing_wear_temperature_ramps_slowly(clean):
    X, Xf, _, _, s, e = run(clean, "bearing_wear")
    d = Xf[:, IDX["TT"]] - X[:, IDX["TT"]]
    assert d[e - 1] > 15 and d[s + 5] < 1.0 and d[e - 1] > d[(s + e) // 2]


def test_lubrication_loss_temperature_jumps(clean):
    X, Xf, *_ = run(clean, "lubrication_loss")
    assert (Xf[:, IDX["TT"]] - X[:, IDX["TT"]]).max() > 15


def test_valve_blockage_pressure_up_current_down(clean):
    X, Xf, _, _, s, e = run(clean, "valve_blockage")
    seg = slice(s + 60, e)
    assert (Xf[seg, IDX["PT"]] - X[seg, IDX["PT"]]).mean() > 1.5
    assert (Xf[seg, IDX["II"]] - X[seg, IDX["II"]]).mean() < -2.5


def test_suction_starvation_level_drops(clean):
    X, Xf, _, _, s, e = run(clean, "suction_starvation")
    assert (Xf[:, IDX["LT"]] - X[:, IDX["LT"]])[e - 1] < -30


def test_impeller_and_leak_pressure_decrease(clean):
    for fid in ("impeller_degradation", "pipe_leak"):
        X, Xf, _, _, s, e = run(clean, fid)
        assert (Xf[:, IDX["PT"]] - X[:, IDX["PT"]])[e - 1] < -0.8
    X, Xf, _, _, s, e = run(clean, "pipe_leak")
    assert abs((Xf[:, IDX["TT"]] - X[:, IDX["TT"]])[e - 1]) < 1e-9  # rò rỉ: nhiệt độ không đổi


def test_cooling_failure_temperature_rises(clean):
    X, Xf, _, _, s, e = run(clean, "cooling_failure")
    assert (Xf[:, IDX["TT"]] - X[:, IDX["TT"]])[e - 1] > 20


def test_sensor_stuck_is_perfectly_flat(clean):
    X, Xf, _, _, s, e = run(clean, "sensor_stuck", channel="LT")
    assert np.ptp(Xf[s:e, IDX["LT"]]) == 0.0
    assert np.ptp(X[s:e, IDX["LT"]]) > 0.1  # tín hiệu thật vẫn đổi


@pytest.mark.parametrize("sign", [1, -1])
def test_sensor_drift_offset_gain_direction(clean, sign):
    X, Xf, _, _, s, e = run(clean, "sensor_drift", channel="TT", sign=sign)
    d = (Xf - X)[:, IDX["TT"]]
    assert sign * d[e - 1] > 4 and abs(d[s + 3]) < 0.5  # trôi tăng dần
    X, Xf, _, _, s, e = run(clean, "sensor_offset", channel="PT", sign=sign)
    assert sign * (Xf - X)[s + 30 : e, IDX["PT"]].mean() > 0.5
    X, Xf, _, _, s, e = run(clean, "sensor_gain", channel="II", sign=sign)
    ratio = (Xf[s + 60 : e, IDX["II"]] / X[s + 60 : e, IDX["II"]]).mean()
    assert (ratio - 1) * sign > 0.1


def test_sensor_spikes_dropout_saturation_lag(clean):
    X, Xf, _, _, s, e = run(clean, "sensor_spikes", channel="PT")
    assert np.abs(Xf[s:e, IDX["PT"]] - X[s:e, IDX["PT"]]).max() > 1.0
    X, Xf, _, _, s, e = run(clean, "sensor_dropout", channel="TT", dur=120)
    assert (Xf[s:e, IDX["TT"]] == 0.0).all()
    X, Xf, _, _, s, e = run(clean, "sensor_saturation", channel="LT")
    assert Xf[s:e, IDX["LT"]].max() < X[s:e, IDX["LT"]].max() and np.ptp(Xf[s:e, IDX["LT"]]) < np.ptp(X[s:e, IDX["LT"]])
    X, Xf, _, _, s, e = run(clean, "sensor_lag", channel="II")
    assert np.diff(Xf[s:e, IDX["II"]]).std() < np.diff(X[s:e, IDX["II"]]).std()


@pytest.mark.parametrize("sign", [1, -1])
def test_regime_change_is_normal_and_consistent(clean, sign):
    X, Xf, labels, events, s, e = run(clean, "regime_change", sign=sign)
    mid = slice(s + 120, e)
    d = {k: (Xf[mid, IDX[k]] - X[mid, IDX[k]]).mean() for k in ("PT", "TT", "LT", "II")}
    assert abs(d["II"]) > 1.0  # có dịch chuyển rõ rệt
    assert d["PT"] * d["II"] > 0 and d["TT"] * d["II"] > 0  # áp suất, nhiệt độ cùng hướng với tải
    assert d["LT"] * d["II"] < 0  # tải tăng thì mức bể giảm (liên kết trong mô phỏng)
    load = (Xf[mid, IDX["II"]] - 14.0) / 17.0
    assert 0.68 < load.mean() < 1.02  # luôn trong dải vận hành bình thường (0,70-1,00)
    assert labels.sum() == 0 and not events[0]["is_fault"]


def test_load_gains_match_the_simulator_exactly():
    """Hệ số liên kết LOAD_GAIN phải khớp đúng với cách bộ mô phỏng phản ứng khi tải đổi."""
    from core.simulator import LOAD_GAIN

    n = 4000
    base = simulate_normal(n, 9)
    shifted = simulate_normal(n, 9, load_delta=np.full(n, 0.1))  # cùng seed nên nhiễu giống hệt
    for k, g in LOAD_GAIN.items():
        assert (shifted - base)[:, IDX[k]].mean() == pytest.approx(g * 0.1, abs=1e-6), k


def test_injected_regime_change_follows_simulator_physics(clean):
    """Sự kiện đổi chế độ chèn vào phải có cùng tỷ lệ giữa các kênh như khi tải thật sự đổi."""
    from core.simulator import LOAD_GAIN

    X, ref = clean
    req = FaultRequest("regime_change", 4000, 240 * SAMPLES_PER_MIN, 1.0, None, -1)
    Xf, _, _ = inject(X, [req], ref)
    mid = slice(4000 + 900, 4000 + 240 * SAMPLES_PER_MIN)  # đã vào trạng thái ổn định
    d = {k: (Xf - X)[mid, IDX[k]].mean() for k in LOAD_GAIN}
    for k in ("PT", "LT", "TT"):
        assert d[k] / d["II"] == pytest.approx(LOAD_GAIN[k] / LOAD_GAIN["II"], rel=0.12), k


def test_values_clipped_to_sensor_range(clean):
    X, ref = clean
    reqs = [FaultRequest("suction_starvation", 3000, 6 * 55, 1.0), FaultRequest("valve_blockage", 8000, 600, 1.0)]
    Xf, *_ = inject(X, reqs, ref, seed=2)
    for k in KEYS:
        assert Xf[:, IDX[k]].min() >= CH[k].vmin and Xf[:, IDX[k]].max() <= CH[k].vmax


def test_injection_is_deterministic(clean):
    X, ref = clean

    def req():
        return [FaultRequest("cavitation", 5000, 300, 0.8)]

    a, *_ = inject(X, req(), ref, seed=3)
    b, *_ = inject(X, req(), ref, seed=3)
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        (dict(severity=0.0), "Độ lớn"),
        (dict(severity=1.5), "Độ lớn"),
        (dict(duration=2), "Thời lượng"),
        (dict(duration=10**6), "Thời lượng"),
        (dict(start=3), "bắt đầu"),
        (dict(start=10**6 - 10), "vượt quá"),
        (dict(sign=0), "Hướng"),
    ],
)
def test_validation_rejects_out_of_range(kwargs, fragment):
    base = dict(fault_id="cavitation", start=1000, duration=300, severity=0.5)
    base.update(kwargs)
    errs = validate_request(FaultRequest(**base), 10**6)
    assert any(fragment in e for e in errs)


def test_validation_sensor_fault_requires_channel():
    assert validate_request(FaultRequest("sensor_drift", 1000, 1000, 0.5, None), 10**5)
    assert not validate_request(FaultRequest("sensor_drift", 1000, 1000, 0.5, "PT"), 10**5)
    assert not validate_request(FaultRequest("cavitation", 1000, 300, 0.5), 10**5)


def test_inject_raises_on_invalid(clean):
    X, ref = clean
    with pytest.raises(ValueError):
        inject(X, [FaultRequest("cavitation", 1000, 300, 5.0)], ref)


def test_test_schedule_covers_all_types_without_overlap():
    rng = np.random.default_rng(0)
    n = 14 * SAMPLES_PER_DAY
    reqs = build_test_schedule(rng, int(n * 0.7), n)
    assert sorted(r.fault_id for r in reqs) == sorted(FAULT_IDS)
    reqs.sort(key=lambda r: r.start)
    for a, b in zip(reqs, reqs[1:]):
        assert a.end < b.start
    assert reqs[0].start >= int(n * 0.7) and reqs[-1].end <= n
    assert all(not validate_request(r, n) for r in reqs)


def test_make_request_valid_and_returns_none_when_no_room():
    rng = np.random.default_rng(1)
    for _ in range(50):
        r = make_request(rng, 6000, 500)
        assert r is not None and not validate_request(r, 6000)
    assert make_request(rng, 600, 590, fault_id="bearing_wear") is None
