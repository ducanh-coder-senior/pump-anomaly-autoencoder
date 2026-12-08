"""Tab Giám sát SCADA: đồng hồ kim, P&ID, trend, bảng báo động, cập nhật mỗi giây."""

from __future__ import annotations

import time

import streamlit as st

from core.config import CH, KEYS, MODEL_LABELS

from .common import MODE_LABEL, esc, get_session, new_session, table
from .svg import gauge_card, pid_svg, trend_svg

WINDOWS = {"30 phút": 180, "2 giờ": 720, "6 giờ": 2160}


def _toggle_play():
    s = get_session()
    s.playing = not s.playing


def _quick_speed(v: float):
    s = get_session()
    s.speed = float(v)
    st.session_state["speed_slider"] = int(v)  # đồng bộ với thanh kéo ở tab Tùy chỉnh


def _inject_now():
    try:
        get_session().inject_random(mode="auto", preempt=True)  # chủ động: nhường chỗ sự cố tự động đang chờ
        st.session_state.pop("scada_msg", None)
    except ValueError as e:
        st.session_state["scada_msg"] = str(e)


def _restart():
    new_session()


def render():
    sess = get_session()
    c = st.columns([1.1, 1.2, 1.5, 0.7, 0.7, 0.7, 2.2])
    c[0].button("⏸ Tạm dừng" if sess.playing else "▶ Chạy", on_click=_toggle_play, key="btn_play", width="stretch")
    c[1].button("⏮ Phiên mới", on_click=_restart, key="btn_new", width="stretch")
    c[2].button("⚡ Sự cố ngẫu nhiên", on_click=_inject_now, key="btn_inject", width="stretch")
    for col, v in zip(c[3:6], (1, 10, 60)):
        col.button(f"{v}×", on_click=_quick_speed, args=(v,), key=f"spd_{v}", width="stretch")
    c[6].markdown(
        f'<div class="muted" style="padding-top:8px">Tốc độ phát lại hiện tại: <b>{sess.speed:g}×</b> '
        f"(1 giây thực = {sess.speed:g} giây dữ liệu)</div>",
        unsafe_allow_html=True,
    )
    if st.session_state.get("scada_msg"):
        st.warning(st.session_state["scada_msg"])
    st.radio(
        "Cửa sổ xu hướng", list(WINDOWS), horizontal=True, key="trend_label", index=0, label_visibility="collapsed"
    )
    _live()


def _overall_state(cur: dict) -> tuple[str, str, str]:
    worst_limit = max(cur["states"].values())
    st_ = max(worst_limit, cur["model_state"])
    return {
        0: ("BÌNH THƯỜNG", "ok", "status-ok"),
        1: ("CẢNH BÁO", "yellow", "status-warn"),
        2: ("BÁO ĐỘNG", "red", "status-alarm"),
    }[st_]


@st.fragment(run_every=1)
def _live():
    sess = get_session()
    now = time.monotonic()
    last = st.session_state.get("_last_tick", now)
    st.session_state["_last_tick"] = now
    if sess.playing:
        sess.advance(min(max(now - last, 0.0), 3.0))
    cur = sess.current()
    reveal = st.session_state.get("reveal", False)

    label, sev_cls, _ = _overall_state(cur)
    suspect = sess.suspect_channel()
    sus_txt = f" · kênh nghi ngờ <b>{CH[suspect].tag}</b>" if suspect and cur["model_state"] > 0 else ""
    end_txt = ' · <span class="sev ack">HẾT DỮ LIỆU PHIÊN</span>' if sess.finished else ""
    demo_txt = '<span class="chip">Chế độ trình diễn</span>' if sess.demo else ""
    st.markdown(
        f'<div class="banner"><span class="sev {sev_cls}" style="font-size:13px;padding:4px 12px">{label}</span>'
        f'<span class="chip">Thời gian dữ liệu <b>{cur["time"]}</b></span>'
        f'<span class="chip">Mô hình <b>{esc(MODEL_LABELS[sess.model])}</b></span>'
        f'<span class="chip">Điểm bất thường <b>{max(0.0, cur["score_norm"]):.1f}×</b> ngưỡng{sus_txt}</span>{demo_txt}{end_txt}</div>',
        unsafe_allow_html=True,
    )

    # --- 4 đồng hồ kim
    cols = st.columns(4)
    for col, key in zip(cols, KEYS):
        w, a = sess.limits[key]
        col.markdown(gauge_card(cur["values"][key], key, w, a), unsafe_allow_html=True)

    # --- P&ID + trạng thái thiết bị
    left, right = st.columns([1.75, 1])
    pid = pid_svg(
        cur["values"], cur["states"], running=not sess.finished, model_state=cur["model_state"], suspect=suspect
    )
    left.markdown(f'<div class="pcard"><h4>Sơ đồ quy trình (P&amp;ID)</h4>{pid}</div>', unsafe_allow_html=True)

    hidden = sess.mode == "auto" and not reveal
    n_active = "ẩn (chế độ tự động)" if hidden else str(sess.active_fault_count())
    unack = sum(1 for a in sess.alarms if not a["acked"])
    ms_txt = {0: "Bình thường", 1: "Cảnh báo vàng", 2: "Báo động đỏ"}[cur["model_state"]]
    ms_cls = {0: "status-ok", 1: "status-warn", 2: "status-alarm"}[cur["model_state"]]
    rows = [
        ["Bơm P-101", '<span class="status-ok">Đang chạy</span>' if not sess.finished else "Dừng"],
        ["Van XV-201", '<span class="status-ok">Mở</span>'],
        ["Chế độ sự cố", MODE_LABEL[sess.mode]],
        ["Sự cố đang diễn ra", esc(n_active)],
        ["Trạng thái mô hình", f'<span class="{ms_cls}">{ms_txt}</span>'],
        ["Báo động chưa xác nhận", str(unack)],
        ["Thời gian dữ liệu", cur["time"]],
    ]
    right.markdown(
        '<div class="pcard"><h4>Trạng thái thiết bị</h4>'
        + table(["Thiết bị", "Trạng thái"], rows, raw_cols={1})
        + '<div class="muted" style="margin-top:10px">Ký hiệu theo ISA-5.1: LT, PT, TT, II là bộ đo mức, '
        "áp suất, nhiệt độ và dòng điện; số 101 là số hiệu cụm thiết bị. Vòng tím nhấp nháy là kênh "
        "mô hình nghi ngờ nhất.</div></div>",
        unsafe_allow_html=True,
    )

    # --- trend
    win = WINDOWS[st.session_state.get("trend_label", "30 phút")]
    st.markdown(
        f'<div class="pcard"><h4>Xu hướng (trend) · vùng vàng/đỏ là cảnh báo của mô hình</h4>'
        f"{trend_svg(sess, win, reveal)}</div>",
        unsafe_allow_html=True,
    )

    # --- bảng báo động
    ar = []
    for a in sess.alarms[:12]:
        lvl = f'<span class="sev {a["level"]}">{"ĐỎ" if a["level"] == "red" else "VÀNG"}</span>'
        stt = (
            '<span class="sev ack">ĐÃ XÁC NHẬN</span>'
            if a["acked"]
            else f'<span class="sev {a["level"]}">CHƯA XÁC NHẬN</span>'
        )
        ar.append([a["time"], esc(a["tag"]), lvl, esc(a["source"]), esc(a["message"]), stt])
    body = (
        table(["Thời gian", "Thẻ", "Mức", "Nguồn", "Thông điệp", "Trạng thái"], ar, raw_cols={0, 1, 2, 3, 4, 5})
        if ar
        else '<div class="muted">Chưa có báo động.</div>'
    )
    st.markdown(f'<div class="pcard"><h4>Bảng báo động</h4>{body}</div>', unsafe_allow_html=True)
    st.button("✔ Xác nhận tất cả báo động", key="btn_ack", on_click=lambda: get_session().ack_all())
