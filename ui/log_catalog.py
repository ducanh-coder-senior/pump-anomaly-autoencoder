"""Tab Nhật ký (có Hiện đáp án) và tab Danh mục sự cố."""

from __future__ import annotations

import streamlit as st

from core.config import CH, MODEL_LABELS, MODEL_ORDER
from core.faults import AFFECTED, FAULTS

from .common import MODE_LABEL, get_session, table


def render_log():
    st.toggle("Hiện đáp án (loại sự cố của chế độ tự động)", key="reveal")
    _log_live()


@st.fragment(run_every=2)
def _log_live():
    """Bảng nhật ký tự cập nhật mỗi 2 giây, để sự cố mới và độ trễ phát hiện hiện ra mà không cần thao tác."""
    sess = get_session()
    reveal = st.session_state.get("reveal", False)
    rows = sess.log_rows(reveal)
    st.markdown("#### Nhật ký sự cố")
    if not rows:
        st.info("Chưa có sự cố nào xảy ra trong phiên.")
    else:
        data = []
        for r in rows:
            if r["latency_min"] is not None:
                lat = f"{r['latency_min']:.1f}"
            else:
                lat = "chưa phát hiện" if r["status"] == "đã kết thúc" and r["is_fault"] else "—"
            data.append(
                [
                    r["id"],
                    MODE_LABEL[r["mode"]],
                    r["channel"],
                    r["name"],
                    r["start"],
                    r["end"],
                    r["first_alarm"],
                    lat,
                    r["status"],
                ]
            )
        st.markdown(
            table(
                [
                    "Mã",
                    "Chế độ",
                    "Kênh",
                    "Loại sự cố",
                    "Bắt đầu",
                    "Kết thúc",
                    "Cảnh báo đầu",
                    "Độ trễ (phút)",
                    "Trạng thái",
                ],
                data,
                num_cols={7},
            ),
            unsafe_allow_html=True,
        )
        if not reveal and any(r["mode"] == "auto" for r in rows):
            st.caption("Cột Kênh và Loại sự cố của chế độ tự động đang được giấu để mô hình được đánh giá khách quan.")
        if sess.demo:
            st.caption(
                "Đang ở chế độ trình diễn: sự cố hiện rõ nhanh hơn kịch bản gốc nên độ trễ ở đây ngắn hơn thí nghiệm "
                "5 seed. Không so sánh trực tiếp với tab Phân tích; tắt chế độ trình diễn ở tab Tùy chỉnh để đo theo kịch bản gốc."
            )

    st.markdown("#### Các mô hình làm tốt đến đâu trên phần phiên đã chạy")
    ev = sess.evaluate_so_far()
    erows = []
    for name in MODEL_ORDER:
        e = ev[name]
        lat = "—" if e["median_latency_min"] is None else f"{e['median_latency_min']:.1f}"
        erows.append([MODEL_LABELS[name], f"{e['detected']}/{e['total']}", str(e["false_alarms_on_normal"]), lat])
    st.markdown(
        table(
            ["Mô hình", "Sự cố phát hiện", "Báo giả trên đổi chế độ bình thường", "Độ trễ trung vị (phút)"],
            erows,
            num_cols={1, 2, 3},
            row_classes=["main" if n == "autoencoder" else "" for n in MODEL_ORDER],
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Chỉ tính các sự cố đã kết thúc. Một sự cố được coi là phát hiện nếu có cửa sổ chồng lấn bị cảnh báo vàng."
    )


def render_catalog():
    st.markdown("#### Danh mục 17 loại sự cố")
    rows = []
    for i, f in enumerate(FAULTS, start=1):
        ch = "Chọn kênh bất kỳ" if f.sensor else ", ".join(CH[k].tag for k in AFFECTED.get(f.id, []))
        rows.append([str(i), f.group, f.name, f.description, ch, f"{f.dur_min}–{f.dur_max}", f.max_effect])
    st.markdown(
        table(
            ["#", "Nhóm", "Sự cố", "Dấu hiệu nhận biết", "Kênh tác động", "Thời lượng (phút)", "Độ lớn tối đa"],
            rows,
            num_cols={0},
        ),
        unsafe_allow_html=True,
    )
    st.markdown("#### Giới hạn khi chỉnh tay")
    lim = [
        [
            c.tag,
            c.name,
            f"{c.vmin:g}–{c.vmax:g} {c.unit}",
            f"{c.warn_range[0]:g}–{c.warn_range[1]:g}",
            f"{c.alarm_range[0]:g}–{c.alarm_range[1]:g}",
        ]
        for c in CH.values()
    ]
    st.markdown(
        table(["Thẻ", "Kênh", "Dải đo cảm biến", "Ngưỡng vàng chỉnh được", "Ngưỡng đỏ chỉnh được"], lim),
        unsafe_allow_html=True,
    )
    st.caption(
        "Độ lớn sự cố nằm trong 0,05–1,0 (1,0 là biên độ tối đa của từng loại). Thời lượng bị giới hạn theo "
        "từng loại như bảng trên. Sự cố chỉ được chèn vào tương lai của phiên. Mọi giá trị được chặn trong dải đo."
    )
