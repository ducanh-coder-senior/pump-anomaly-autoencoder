"""Tab Tùy chỉnh: ba chế độ sự cố, ngưỡng cảnh báo, độ nhạy mô hình, tốc độ, mô hình, phiên mới.

Mọi thanh kéo đều có giới hạn hợp lý; giá trị không hợp lệ bị từ chối kèm giải thích."""

from __future__ import annotations

import streamlit as st

from core.config import CH, KEYS, MODEL_LABELS, MODEL_ORDER, SAMPLE_SECONDS, SAMPLES_PER_MIN
from core.faults import AFFECTED, FAULT_BY_ID, FAULTS, SEV_MAX, SEV_MIN, FaultRequest

from .common import get_session, new_session

CH_FMT = lambda k: f"{CH[k].tag} · {CH[k].name}"  # noqa: E731


def render():
    sess = get_session()
    left, right = st.columns(2)
    with left:
        _fault_modes(sess)
        _demo_box(sess)
        _model_and_speed(sess)
    with right:
        _limits(sess)
        _sensitivity(sess)
        _new_session_box(sess)


# ------------------------------------------------------------------ chế độ sự cố
def _fault_modes(sess):
    with st.container(border=True):
        st.markdown("**Chế độ sự cố**")
        mode = st.radio(
            "Chế độ",
            ["auto", "manual", "list"],
            format_func=lambda m: {
                "auto": "Tự động (nhãn được giấu)",
                "manual": "Chỉnh tay",
                "list": "Chọn từ danh sách",
            }[m],
            index=["auto", "manual", "list"].index(sess.mode),
            key="mode_radio",
            label_visibility="collapsed",
        )
        sess.mode = mode
        if mode == "auto":
            _auto(sess)
        elif mode == "manual":
            _manual(sess)
        else:
            _list(sess)


def _on_auto_change():
    s = get_session()
    ss = st.session_state
    s.auto_interval_min = int(ss.get("auto_int", s.auto_interval_min))
    s.auto_every_s = int(ss.get("auto_every", s.auto_every_s))
    s.auto_max_minutes = int(ss.get("auto_maxdur", s.auto_max_minutes))
    s.auto_on = bool(ss.get("auto_on", s.auto_on))
    s.reset_auto_timer()


def _auto(sess):
    if sess.demo:
        st.slider(
            "Chèn sự cố tự động mỗi (giây thực)",
            10,
            120,
            int(sess.auto_every_s),
            key="auto_every",
            on_change=_on_auto_change,
        )
    else:
        st.slider(
            "Chèn sự cố ngẫu nhiên mỗi (phút dữ liệu)",
            1,
            60,
            sess.auto_interval_min,
            key="auto_int",
            on_change=_on_auto_change,
        )
    st.slider(
        "Thời lượng tối đa của sự cố tự động (phút dữ liệu)",
        30,
        480,
        sess.auto_max_minutes,
        15,
        key="auto_maxdur",
        on_change=_on_auto_change,
    )
    st.caption(
        "Loại sự cố có thời lượng tối thiểu dài hơn mức này (ví dụ mòn ổ trục cần ít nhất 240 phút) "
        "sẽ không được chọn tự động. Muốn thử các loại chậm, hãy tăng thanh kéo này hoặc chèn bằng tay."
    )
    st.toggle("Bật chèn tự động trong lúc giám sát", value=sess.auto_on, key="auto_on", on_change=_on_auto_change)
    st.caption(
        "Mỗi lần, hệ thống tự chọn ngẫu nhiên loại sự cố, kênh, độ lớn và thời lượng. Chỉ chèn thêm khi "
        "không còn sự cố nào đang chạy hoặc đang chờ. Mô hình không biết nhãn. Loại sự cố chỉ hiện khi bấm "
        "Hiện đáp án ở tab Nhật ký."
    )


def _remaining_minutes(sess) -> int:
    return int((sess.n - 1 - sess.pos) / SAMPLES_PER_MIN)


def _insert(sess, req: FaultRequest):
    try:
        ev = sess.add_fault(req, preempt=True)  # hành động chủ động: nhường chỗ các sự cố tự động chưa bắt đầu
        gap = req.start - sess.pos  # số mẫu từ bây giờ đến lúc sự cố bắt đầu
        when = (
            f"khoảng {gap * SAMPLE_SECONDS / sess.speed:.0f} giây thực nữa"
            if sess.demo
            else f"sau {gap / SAMPLES_PER_MIN:.0f} phút dữ liệu"
        )
        st.success(
            f"Đã chèn sự cố {ev['id']}: {ev['name']} · kênh {ev['channel']}. Bắt đầu {when}. "
            "Các sự cố tự động chưa bắt đầu (nếu có) đã được hủy để nhường chỗ."
        )
    except ValueError as e:
        st.error(str(e).replace("\n", " · "))


def _fault_picker(prefix: str, only_real: bool = False):
    pool = [f for f in FAULTS if f.is_fault] if only_real else list(FAULTS)
    fid = st.selectbox(
        "Loại sự cố", [f.id for f in pool], format_func=lambda i: FAULT_BY_ID[i].name, key=f"{prefix}_fault"
    )
    spec = FAULT_BY_ID[fid]
    channel = None
    if spec.sensor:
        channel = st.selectbox("Kênh bị lỗi", KEYS, format_func=CH_FMT, key=f"{prefix}_ch")
    else:
        aff = ", ".join(CH[k].tag for k in AFFECTED.get(fid, []))
        st.caption(f"Kênh bị tác động: {aff}")
    st.caption(f"Dấu hiệu: {spec.description}. Tối đa: {spec.max_effect}.")
    return spec, channel


def _manual(sess):
    spec, channel = _fault_picker("m")
    sign = 1
    if spec.sensor or spec.id == "regime_change":
        d = st.radio("Hướng", ["Tăng", "Giảm"], horizontal=True, key=f"m_sign_{spec.id}")
        sign = 1 if d == "Tăng" else -1
    sev = st.slider("Độ lớn", SEV_MIN, SEV_MAX, 0.7, 0.05, key="m_sev")
    dur = st.slider(
        "Thời lượng (phút dữ liệu)",
        spec.dur_min,
        spec.dur_max,
        (spec.dur_min + spec.dur_max) // 2,
        key=f"m_dur_{spec.id}",
    )
    if sess.demo:  # trình diễn: thời điểm bắt đầu tính bằng giây thực
        delay_s = st.slider("Bắt đầu sau (giây thực)", 0.0, 15.0, float(sess.start_delay_s), 1.0, key="m_delay_s")
        start = sess.earliest_free(preempt=True, lead=sess.lead_samples(delay_s))
        wait_s = (start - sess.pos) * SAMPLE_SECONDS / sess.speed
        if wait_s > delay_s + 1:
            st.caption(f"Đang có sự cố khác diễn ra, nên sự cố mới chỉ bắt đầu được sau khoảng {wait_s:.0f} giây thực.")
        room = (sess.n - 1 - start) // SAMPLES_PER_MIN
        if room < dur:
            st.warning(
                f"Phiên chỉ còn khoảng {room} phút dữ liệu sau khi sự cố bắt đầu, còn sự cố này cần {dur} phút. "
                "Hãy giảm thời lượng, chọn sự cố ngắn hơn, hoặc bấm Tạo phiên mới."
            )
            return
        if st.button("Chèn sự cố", key="m_go", type="primary"):
            _insert(sess, FaultRequest(spec.id, start, dur * SAMPLES_PER_MIN, sev, channel, sign, mode="manual"))
        return
    min_delay = max(1, -(-(sess.earliest_free(preempt=True) - sess.pos) // SAMPLES_PER_MIN))  # làm tròn lên
    remaining = _remaining_minutes(sess)
    max_delay = min(min_delay + 119, remaining - dur)
    if max_delay <= min_delay:
        st.warning(
            f"Phiên chỉ còn khoảng {remaining} phút dữ liệu, còn sự cố này cần {min_delay + dur} phút "
            f"(chờ {min_delay} phút rồi kéo dài {dur} phút). Hãy giảm thời lượng, chọn sự cố ngắn hơn, "
            "hoặc bấm Tạo phiên mới."
        )
        return
    if min_delay > 1:
        st.caption(f"Đang có sự cố khác diễn ra, nên sự cố mới chỉ có thể bắt đầu sau {min_delay} phút dữ liệu nữa.")
    delay = st.slider(
        "Bắt đầu sau (phút dữ liệu)", min_delay, max_delay, min(min_delay + 4, max_delay), key=f"m_delay_{min_delay}"
    )
    if st.button("Chèn sự cố", key="m_go", type="primary"):
        _insert(
            sess,
            FaultRequest(
                spec.id, sess.pos + delay * SAMPLES_PER_MIN, dur * SAMPLES_PER_MIN, sev, channel, sign, mode="manual"
            ),
        )


def _list(sess):
    spec, channel = _fault_picker("l")
    if st.button("Chèn sự cố", key="l_go", type="primary"):
        if sess.finished:
            st.error("Phiên đã hết dữ liệu. Hãy bấm Phiên mới (ở tab Giám sát SCADA) hoặc Tạo phiên mới.")
            return
        start = sess.earliest_free(preempt=True)  # sớm nhất có thể, sau các sự cố đang diễn ra
        room = (sess.n - 1 - start) // SAMPLES_PER_MIN  # số phút dữ liệu còn lại từ lúc đó
        dur = min(
            (spec.dur_min + spec.dur_max) // 2, room - 2
        )  # thu ngắn nếu phiên sắp hết, nhưng không dưới mức tối thiểu
        if dur < spec.dur_min:
            wait = (start - sess.pos) // SAMPLES_PER_MIN
            st.error(
                f"Phiên chỉ còn khoảng {room} phút dữ liệu sau khi chờ {wait} phút, còn sự cố này cần tối thiểu "
                f"{spec.dur_min} phút. Hãy chọn sự cố ngắn hơn hoặc bấm Tạo phiên mới."
            )
            return
        _insert(sess, FaultRequest(spec.id, start, dur * SAMPLES_PER_MIN, 0.7, channel, 1, mode="list"))


# ------------------------------------------------------------------ chế độ trình diễn
def _on_demo_change():
    s = get_session()
    ss = st.session_state
    s.demo = bool(ss.get("demo_on", s.demo))
    s.start_delay_s = float(ss.get("demo_delay", s.start_delay_s))
    s.demo_onset_min = int(ss.get("demo_onset", s.demo_onset_min))
    s.reset_auto_timer()


def _demo_box(sess):
    with st.container(border=True):
        st.markdown("**Chế độ trình diễn**")
        st.toggle("Sự cố xuất hiện ngay và hiện rõ nhanh", value=sess.demo, key="demo_on", on_change=_on_demo_change)
        st.slider(
            "Sự cố bắt đầu sau (giây thực)",
            0.0,
            15.0,
            float(sess.start_delay_s),
            1.0,
            key="demo_delay",
            on_change=_on_demo_change,
            disabled=not sess.demo,
        )
        st.slider(
            "Thời gian để sự cố tăng dần đạt độ lớn đầy đủ (phút dữ liệu)",
            1,
            30,
            int(sess.demo_onset_min),
            key="demo_onset",
            on_change=_on_demo_change,
            disabled=not sess.demo,
        )
        st.caption(
            "Dành cho lúc trình bày: sự cố bắt đầu sau vài giây thực và các sự cố tăng dần (trôi, rò rỉ, mòn ổ "
            "trục, quá nhiệt...) đạt độ lớn đầy đủ chỉ sau vài phút dữ liệu. Nên để tốc độ 60× để từ lúc chèn đến "
            "lúc có cảnh báo chỉ khoảng 5-10 giây thực. Chế độ này chỉ ảnh hưởng phiên giám sát; kết quả ở tab "
            "Phân tích không đổi. Độ trễ trong tab Nhật ký sẽ ngắn hơn thí nghiệm, nên tắt chế độ này nếu muốn "
            "đo độ trễ theo kịch bản gốc."
        )


# ------------------------------------------------------------------ mô hình và tốc độ
def _on_speed():
    get_session().speed = float(st.session_state["speed_slider"])


def _model_and_speed(sess):
    with st.container(border=True):
        st.markdown("**Mô hình và tốc độ phát lại**")
        model = st.selectbox(
            "Mô hình quyết định cảnh báo",
            MODEL_ORDER,
            format_func=MODEL_LABELS.get,
            index=MODEL_ORDER.index(sess.model),
            key="model_sel",
        )
        if model != sess.model:
            sess.set_model(model)
        st.slider("Tốc độ phát lại (×)", 1, 60, int(sess.speed), key="speed_slider", on_change=_on_speed)
        st.caption(
            "1× là 1 giây thực = 1 giây dữ liệu; 10× là 1 giây thực = 10 giây dữ liệu "
            "(đúng 1 mẫu mỗi giây vì lấy mẫu 10 giây)."
        )


# ------------------------------------------------------------------ ngưỡng cảnh báo
def _limits(sess):
    with st.container(border=True):
        st.markdown("**Ngưỡng cảnh báo theo giá trị**")
        bad = False
        for k in KEYS:
            c = CH[k]
            a, b = st.columns(2)
            w = a.slider(
                f"{c.tag} vàng ({c.unit})",
                c.warn_range[0],
                c.warn_range[1],
                float(sess.limits[k][0]),
                0.1,
                key=f"w_{k}",
            )
            al = b.slider(
                f"{c.tag} đỏ ({c.unit})",
                c.alarm_range[0],
                c.alarm_range[1],
                float(sess.limits[k][1]),
                0.1,
                key=f"a_{k}",
            )
            if w >= al:
                bad = True
                st.warning(f"{c.tag}: ngưỡng đỏ phải cao hơn ngưỡng vàng. Giữ nguyên giá trị cũ.")
            else:
                sess.limits[k] = [w, al]
        if not bad:
            st.caption("Vàng là cảnh báo sớm, đỏ là báo động. Áp dụng ngay cho đồng hồ, trend và bảng báo động.")


def _sensitivity(sess):
    with st.container(border=True):
        st.markdown("**Độ nhạy cảnh báo của mô hình**")
        y = st.slider("Ngưỡng vàng (× ngưỡng chuẩn)", 0.6, 2.0, float(sess.yellow_norm), 0.1, key="yn")
        r = st.slider("Ngưỡng đỏ (× ngưỡng chuẩn)", 1.5, 6.0, float(sess.red_norm), 0.1, key="rn")
        if r < y + 0.3:
            st.warning("Ngưỡng đỏ phải cao hơn ngưỡng vàng ít nhất 0,3. Giữ nguyên giá trị cũ.")
        else:
            sess.yellow_norm, sess.red_norm = y, r
        st.caption(
            "1,0 là ngưỡng chuẩn (phân vị 99,5% điểm bình thường trên validation). "
            "Giảm xuống để nhạy hơn nhưng dễ báo giả hơn."
        )


def _new_session_box(sess):
    with st.container(border=True):
        st.markdown("**Phiên giám sát mới**")
        hours = st.slider("Độ dài phiên (giờ dữ liệu)", 2, 48, min(sess.hours, 48), key="hours_sel")
        seed = st.number_input("Seed", 0, 9999, sess.seed, key="seed_sel")
        if st.button("Tạo phiên mới", key="new_go", type="primary"):
            new_session(hours=int(hours), seed=int(seed))
            st.success("Đã tạo phiên mới. Chuyển sang tab Giám sát SCADA để xem.")
        st.caption("Tạo phiên mới sẽ xóa sự cố, báo động và đưa thời gian về đầu; các cài đặt khác được giữ lại.")
