"""Kiểm thử chế độ trình diễn: sự cố bắt đầu ngay, tăng dần đạt độ lớn đầy đủ nhanh, chèn tự động theo giây thực.

Chế độ này chỉ ảnh hưởng phiên giám sát; thí nghiệm 5 seed vẫn dùng hình dạng sự cố gốc (onset = None)."""

import numpy as np
import pytest

from core.config import IDX, SAMPLES_PER_MIN
from core.faults import FaultRequest, build_test_schedule, inject, validate_request
from core.session import Session

START = 4000
ONSET = 30  # 5 phút dữ liệu


def delta(clean, fid, channel_key, onset, sev=1.0, ch=None, dur_min=None):
    from core.faults import FAULT_BY_ID

    X, ref = clean
    d = (dur_min or FAULT_BY_ID[fid].dur_min) * SAMPLES_PER_MIN
    Xf, _, _ = inject(X, [FaultRequest(fid, START, d, sev, ch, 1, onset=onset)], ref, seed=1)
    return (Xf - X)[:, IDX[channel_key]], d


@pytest.mark.parametrize(
    "fid,key,ch",
    [
        ("bearing_wear", "TT", None),
        ("suction_starvation", "LT", None),
        ("impeller_degradation", "PT", None),
        ("pipe_leak", "PT", None),
        ("cooling_failure", "TT", None),
        ("sensor_drift", "PT", "PT"),
    ],
)
def test_onset_makes_gradual_faults_reach_full_effect_quickly(clean, fid, key, ch):
    slow, d = delta(clean, fid, key, None, ch=ch)
    fast, _ = delta(clean, fid, key, ONSET, ch=ch)
    end = START + d - 1
    full = fast[end]
    assert abs(slow[START + ONSET + 5]) < 0.35 * abs(slow[end])  # gốc: sau 6 phút mới đạt rất ít
    assert abs(fast[START + ONSET + 5]) > 0.93 * abs(full)  # trình diễn: gần đủ độ lớn sau 6 phút
    assert abs(fast[START + 5]) < 0.4 * abs(full)  # vẫn tăng dần chứ không nhảy bậc
    assert abs(full) == pytest.approx(abs(slow[end]), rel=0.08)  # độ lớn cuối cùng giữ nguyên


@pytest.mark.parametrize("fid", ["sensor_stuck", "sensor_dropout", "sensor_lag", "sensor_saturation", "sensor_spikes"])
def test_onset_does_not_change_non_gradual_faults(clean, fid):
    from core.faults import FAULT_BY_ID

    X, ref = clean
    d = FAULT_BY_ID[fid].dur_min * SAMPLES_PER_MIN  # thời lượng hợp lệ của từng loại
    a, _, _ = inject(X, [FaultRequest(fid, START, d, 0.8, "TT", 1)], ref, seed=2)
    b, _, _ = inject(X, [FaultRequest(fid, START, d, 0.8, "TT", 1, onset=ONSET)], ref, seed=2)
    assert np.array_equal(a, b)


def test_onset_validation():
    assert any("1 mẫu" in e for e in validate_request(FaultRequest("cavitation", 1000, 300, 0.5, onset=0), 10**5))
    assert not validate_request(FaultRequest("cavitation", 1000, 300, 0.5, onset=5), 10**5)


def test_experiment_schedule_keeps_original_shapes():
    rng = np.random.default_rng(0)
    assert all(r.onset is None for r in build_test_schedule(rng, 70000, 120960))


# ------------------------------------------------------------------ phiên
@pytest.fixture()
def demo_sess(fast_bundle):
    s = Session(fast_bundle, hours=24, seed=42, speed=60)
    s.auto_on = False
    return s


def test_demo_is_default_and_speed_default_is_60(fast_bundle):
    s = Session(fast_bundle, hours=8, seed=1)
    assert s.demo and s.speed == 60 and s.start_delay_s == 3.0 and s.demo_onset_min == 5 and s.auto_every_s == 30


def test_lead_samples_follow_real_seconds_and_speed(demo_sess):
    s = demo_sess
    assert s.lead_samples() == 18  # 3 giây thực × 6 mẫu/giây ở 60×
    assert s.lead_samples(0) == 1  # bắt đầu ngay ở mẫu kế tiếp
    s.speed = 10
    assert s.lead_samples() == 3
    s.demo = False
    assert s.lead_samples() == SAMPLES_PER_MIN  # tắt trình diễn: 1 phút dữ liệu như thiết kế gốc


def test_add_fault_sets_onset_only_in_demo_mode(demo_sess):
    s = demo_sess
    s.add_fault(FaultRequest("pipe_leak", s.pos + 5, 720, 0.7, mode="list"))
    assert s.requests[0].onset == 5 * SAMPLES_PER_MIN
    s.demo = False
    s.add_fault(FaultRequest("pipe_leak", s.earliest_free(), 720, 0.7, mode="list"))
    assert s.requests[1].onset is None
    s.demo = True
    s.add_fault(FaultRequest("cavitation", s.earliest_free(), 300, 0.7, mode="list", onset=7))
    assert s.requests[2].onset == 7  # onset đặt rõ thì được giữ nguyên


def test_first_auto_fault_appears_within_seconds(fast_bundle):
    s = Session(fast_bundle, hours=24, seed=7, speed=60)  # auto bật, trình diễn bật
    p0 = s.pos
    for _ in range(8):
        s.advance(1.0)
        if s.events:
            break
    assert s.events, "sự cố tự động đầu tiên phải xuất hiện trong vài giây thực"
    ev = s.events[0]
    assert ev["mode"] == "auto" and ev["start"] - p0 <= 6 * 12  # bắt đầu trong khoảng 12 giây thực kể từ lúc mở phiên
    assert ev["end"] - ev["start"] <= 120 * SAMPLES_PER_MIN


def test_auto_cadence_follows_real_seconds_and_never_overlaps(fast_bundle):
    s = Session(fast_bundle, hours=24, seed=11, speed=60)
    s.auto_every_s = 10
    for _ in range(150):  # 150 giây thực = 150 phút dữ liệu
        s.advance(1.0)
    evs = sorted(s.events, key=lambda e: e["start"])
    assert len(evs) >= 2
    assert all(b["start"] >= a["end"] for a, b in zip(evs, evs[1:]))
    assert all(e["end"] - e["start"] <= 120 * SAMPLES_PER_MIN for e in evs)


def test_auto_timer_uses_minutes_when_demo_off(demo_sess):
    s = demo_sess
    s.demo = False
    s.auto_interval_min = 5
    s.reset_auto_timer()
    assert s.next_auto == s.pos + 5 * SAMPLES_PER_MIN


@pytest.mark.parametrize(
    "fid",
    ["valve_blockage", "cavitation", "pipe_leak", "bearing_wear", "sensor_offset", "sensor_spikes", "sensor_dropout"],
)
def test_alarm_appears_within_seconds_after_insert_in_demo_mode(fast_bundle, fid):
    """Mục tiêu trình bày: từ lúc chèn đến cảnh báo đầu tiên của mô hình không quá ~15 giây thực ở 60×."""
    s = Session(fast_bundle, hours=24, seed=42, speed=60)
    s.auto_on = False
    from core.faults import FAULT_BY_ID

    spec = FAULT_BY_ID[fid]
    p0 = s.pos
    ev = s.add_fault(
        FaultRequest(
            fid,
            s.earliest_free(preempt=True),
            (spec.dur_min + spec.dur_max) // 2 * SAMPLES_PER_MIN,
            0.7,
            "PT" if spec.sensor else None,
            1,
            mode="list",
        )
    )
    for _ in range(1, 31):
        s.advance(1.0)
        if ev["id"] in s.first_alarm:
            break
    assert ev["id"] in s.first_alarm, f"{fid}: không có cảnh báo sau 30 giây thực"
    real_seconds = (s.first_alarm[ev["id"]] - p0) / (s.speed / 10)
    assert real_seconds <= 15, (fid, real_seconds)


def test_header_shows_course_name():
    from ui.theme import header_html

    h = header_html("Tự động", 60)
    assert "Trí tuệ Nhân tạo Nâng cao" in h and "Đề tài thạc sĩ" not in h
