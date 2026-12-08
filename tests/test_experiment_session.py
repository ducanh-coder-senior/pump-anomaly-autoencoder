"""Kiểm thử thí nghiệm nhiều seed và phiên realtime (giấu nhãn, chèn sự cố, cảnh báo)."""

import json

import numpy as np
import pytest

from core.config import MODEL_ORDER, SAMPLES_PER_MIN, WINDOW
from core.experiment import load_results, run_experiment, run_seed, save_results
from core.faults import FAULT_IDS, FaultRequest
from core.session import Session


@pytest.fixture(scope="module")
def small_experiment():
    return run_experiment(seeds=(1, 2), days=4, fast=True)


def test_run_seed_structure():
    r = run_seed(1, days=4, fast=True)
    assert set(r["methods"]) == set(MODEL_ORDER)
    assert len(r["events"]) == 17
    for m in r["methods"].values():
        assert 0 <= m["metrics"]["recall"] <= 1 and len(m["events"]) == 17


def test_experiment_aggregate_structure_and_json(small_experiment, tmp_path):
    res = small_experiment
    assert res["params"]["seeds"] == [1, 2] and res["params"]["events_per_seed"] == 17
    assert set(res["methods"]) == set(MODEL_ORDER)
    assert set(res["fault_matrix"]) == set(FAULT_IDS)
    assert set(res["channel_table"]) == {"PT", "TT", "LT", "II"}
    for m in res["methods"].values():
        assert m["event_detection"]["total"] == 2 * 16  # chỉ tính sự cố thật
        assert m["normal_false_alarm"]["total"] == 2
        assert len(m["roc"]["fpr"]) == len(m["roc"]["tpr"]) == 101
    assert len(res["tests"]) == len(MODEL_ORDER) - 1
    path = save_results(res, tmp_path / "e.json")
    assert load_results(path)["params"] == json.loads(json.dumps(res["params"]))  # JSON hợp lệ, không NaN


# ------------------------------------------------------------------ phiên
@pytest.fixture()
def sess(fast_bundle):
    return Session(fast_bundle, hours=8, seed=3, speed=10)


def test_session_scores_use_only_signal(sess, fast_bundle):
    expected = fast_bundle.score_all(sess.X)
    for name in MODEL_ORDER:
        assert np.allclose(sess.scores[name], expected[name], equal_nan=True)


def test_auto_fault_type_hidden_until_reveal(sess):
    sess.inject_random("valve_blockage", mode="auto")
    sess.pos = sess.events[0]["end"] + 1  # đưa phiên qua sự cố
    hidden = sess.log_rows(reveal=False)[0]
    assert hidden["name"] == "ẩn" and hidden["channel"] == "ẩn" and hidden["is_fault"] is None
    shown = sess.log_rows(reveal=True)[0]
    assert "Van nghẹt" in shown["name"]


def test_manual_and_list_modes_show_label_immediately(sess):
    ev = sess.add_fault(FaultRequest("cavitation", sess.pos + 60, 300, 0.8, mode="manual"))
    row = [r for r in sess.log_rows(False) if r["id"] == ev["id"]][0]
    assert "Xâm thực" in row["name"]


def test_future_auto_fault_not_leaked(sess):
    sess.inject_random("cavitation", mode="auto")
    assert sess.log_rows(reveal=True) == []  # chưa đến lúc: chưa lộ cả khi hiện đáp án


def test_cannot_inject_in_past_or_invalid(sess):
    with pytest.raises(ValueError):
        sess.add_fault(FaultRequest("cavitation", sess.pos - 10, 300, 0.8))
    with pytest.raises(ValueError):
        sess.add_fault(FaultRequest("cavitation", sess.pos + 60, 300, 9.0))


def test_injection_only_changes_future(sess):
    before = sess.X[: sess.pos + 1].copy()
    sess.add_fault(FaultRequest("valve_blockage", sess.pos + 60, 300, 1.0))
    assert np.array_equal(before, sess.X[: sess.pos + 1])
    assert not np.array_equal(sess.X_clean[sess.pos + 100], sess.X[sess.pos + 100])


def test_playback_raises_alarm_and_records_latency(sess):
    ev = sess.add_fault(FaultRequest("valve_blockage", sess.pos + 60, 600, 1.0, mode="list"))
    sess.auto_on = False
    sess.advance(1000.0 * 10 / sess.speed)  # chạy hết qua sự cố
    assert sess.pos > ev["end"]
    assert any(a["source"] == "Mô hình" for a in sess.alarms)
    assert ev["id"] in sess.first_alarm and sess.first_alarm[ev["id"]] >= ev["start"]
    row = [r for r in sess.log_rows(False) if r["id"] == ev["id"]][0]
    assert row["latency_min"] is not None and row["status"] == "đã kết thúc"


def test_limit_alarm_when_value_crosses_threshold(sess):
    sess.auto_on = False
    sess.limits["PT"] = [5.0, 5.5]  # hạ ngưỡng để chắc chắn bị vượt
    sess.advance(200.0)
    assert any(a["source"] == "Giá trị" and a["tag"] == "PT-101" for a in sess.alarms)


def test_ack_and_pause_and_speed(sess):
    sess.limits["PT"] = [5.0, 5.5]
    sess.auto_on = False
    sess.playing = False
    p = sess.pos
    sess.advance(50.0)
    assert sess.pos == p  # tạm dừng thì không chạy
    sess.playing = True
    sess.speed = 60
    sess.advance(10.0)  # 10 giây thực x 60 = 600 giây dữ liệu = 60 mẫu
    assert sess.pos - p == 60
    sess.ack_all()
    assert all(a["acked"] for a in sess.alarms)


def test_auto_scheduler_injects_faults_while_running(fast_bundle):
    s = Session(fast_bundle, hours=12, seed=9, speed=60)
    s.auto_interval_min = 1
    s.next_auto = s.pos + 6
    s.advance(60.0)  # 60 giây thực x 60 = 1 giờ dữ liệu
    assert len(s.requests) >= 1 and all(r.mode == "auto" for r in s.requests)


def test_overlapping_faults_rejected_without_leaking_hidden_auto_fault(sess):
    sess.add_fault(FaultRequest("cavitation", sess.pos + 60, 300, 0.8, mode="manual"))
    with pytest.raises(ValueError, match="chồng lấn sự cố SC-001"):
        sess.add_fault(FaultRequest("valve_blockage", sess.pos + 100, 300, 0.8, mode="manual"))
    sess.inject_random("pipe_leak", mode="auto")  # sự cố tự động đang được giấu
    with pytest.raises(ValueError) as e:
        hid = sess.events[-1]
        sess.add_fault(FaultRequest("cavitation", hid["start"] + 5, 300, 0.8, mode="manual"))
    assert "một sự cố khác" in str(e.value) and "SC-" not in str(e.value) and "pipe" not in str(e.value)


def test_auto_injection_never_overlaps_and_starts_after_previous(fast_bundle):
    s = Session(fast_bundle, hours=24, seed=12, speed=60)
    for _ in range(6):
        try:
            s.inject_random(mode="auto")
        except ValueError:
            break
    evs = sorted(s.events, key=lambda e: e["start"])
    assert len(evs) >= 2
    for a, b in zip(evs, evs[1:]):
        assert b["start"] >= a["end"] + WINDOW


def test_auto_scheduler_never_queues_faults_and_keeps_room(fast_bundle):
    """Lỗi người dùng gặp: auto xếp hàng sự cố nối đuôi nhau, chiếm hết phiên nên không chèn tay được nữa."""
    s = Session(fast_bundle, hours=12, seed=42, speed=60)
    s.next_auto = s.pos + 6
    worst = 0
    for _ in range(300):  # 5 giờ dữ liệu ở 60×
        s.advance(1.0)
        worst = max(worst, sum(1 for e in s.events if e["end"] > s.pos))
        if s.finished:
            break
    assert worst <= 1  # tối đa một sự cố đang chạy hoặc đang chờ
    assert (s.n - 1 - s.earliest_free(preempt=True)) // SAMPLES_PER_MIN >= 120  # vẫn còn chỗ để chèn tay
    assert all((e["end"] - e["start"]) <= 120 * SAMPLES_PER_MIN for e in s.events)  # mặc định không quá 120 phút


def test_user_insert_preempts_pending_auto_fault_but_not_active_one(sess):
    sess.inject_random("pipe_leak", mode="auto")  # sự cố tự động đang chờ (chưa bắt đầu)
    pending = sess.events[0]
    req = FaultRequest("valve_blockage", pending["start"] + 6, 300, 1.0, mode="list")
    with pytest.raises(ValueError):  # không preempt thì bị chặn
        sess.add_fault(req)
    ev = sess.add_fault(req, preempt=True)  # chủ động của người dùng: nhường chỗ
    assert sess.last_preempted == 1
    assert [e["id"] for e in sess.events] == [ev["id"]]  # sự cố tự động chưa bắt đầu đã bị hủy
    sess.pos = ev["start"] + 10  # sự cố của người dùng đang diễn ra
    with pytest.raises(ValueError):  # sự cố đang diễn ra thì không hủy được
        sess.add_fault(FaultRequest("cavitation", sess.pos + 6, 300, 0.8, mode="list"), preempt=True)


def test_earliest_free_with_preempt_ignores_pending_events(sess):
    sess.inject_random("pipe_leak", mode="auto")
    assert sess.earliest_free() > sess.events[0]["end"]
    assert sess.earliest_free(preempt=True) == sess.pos + sess.lead_samples()


def test_auto_duration_cap_excludes_slow_faults_but_not_explicit_ones(fast_bundle):
    import numpy as np

    from core.faults import make_request

    rng = np.random.default_rng(3)
    cap = 90 * SAMPLES_PER_MIN
    for _ in range(200):
        r = make_request(rng, 100000, 100, max_duration=cap)
        assert r.duration <= cap and r.fault_id != "bearing_wear"
    r = make_request(rng, 100000, 100, fault_id="bearing_wear", max_duration=cap)  # chỉ định rõ thì không bị giới hạn
    assert r.duration >= 240 * SAMPLES_PER_MIN


def test_earliest_free_moves_after_existing_faults(sess):
    assert sess.earliest_free() == sess.pos + sess.lead_samples()
    ev = sess.add_fault(FaultRequest("cavitation", sess.pos + 60, 300, 0.8, mode="list"))
    assert sess.earliest_free() == ev["end"] + WINDOW


def test_full_session_runs_to_the_end_with_auto_faults(fast_bundle):
    s = Session(fast_bundle, hours=6, seed=21, speed=60)
    s.auto_interval_min = 5
    s.next_auto = s.pos + 6
    for _ in range(400):  # 6 giờ dữ liệu ở 60× = 6 phút thực = 360 giây
        s.advance(1.0)
        if s.finished:
            break
    s.advance(1.0)
    assert s.finished and not s.playing and s.pos == s.n - 1
    assert s.events and s.alarms
    assert np.isfinite(s.X).all()
    evs = sorted(s.events, key=lambda e: e["start"])
    assert all(b["start"] >= a["end"] for a, b in zip(evs, evs[1:]))  # không chồng lấn
    assert set(s.evaluate_so_far()) == set(MODEL_ORDER)


def test_load_or_train_bundle_trains_when_missing(tmp_path):
    from core.training import load_or_train_bundle

    path = tmp_path / "bundle"
    b1 = load_or_train_bundle(path, fast=True)  # chưa có: tự huấn luyện và lưu
    assert (path / "meta.json").exists()
    b2 = load_or_train_bundle(path)  # đã có: nạp lại, không huấn luyện
    assert b2.stats == b1.stats


def test_set_model_recomputes_attribution_and_state(sess):
    sess.set_model("lstm_autoencoder")
    assert sess.model == "lstm_autoencoder" and sess.attr is not None
    sess.set_model("iforest")
    assert sess.attr is None


def test_evaluate_so_far_counts_events(sess):
    sess.add_fault(FaultRequest("valve_blockage", sess.pos + 60, 300, 1.0, mode="list"))
    sess.auto_on = False
    sess.advance(1000.0 * 10 / sess.speed)
    res = sess.evaluate_so_far()
    assert set(res) == set(MODEL_ORDER) and res["autoencoder"]["total"] >= 1
