"""Tab Báo cáo: xuất CSV, Excel, PNG và bản tóm tắt tự động."""

from __future__ import annotations

import re

import streamlit as st

from core import reports
from core.experiment import load_results

from .common import get_session


def _prepared(key: str, label_prepare: str, builder, file_name: str, mime: str, label_download: str):
    """Hai bước: bấm Chuẩn bị để tạo tệp (tránh tạo lại mỗi lần giao diện cập nhật), rồi bấm Tải xuống."""
    c1, c2 = st.columns([1, 1])
    if c1.button(label_prepare, key=f"prep_{key}"):
        with st.spinner("Đang tạo tệp..."):
            st.session_state[f"file_{key}"] = builder()
    data = st.session_state.get(f"file_{key}")
    if data is not None:
        c2.download_button(label_download, data=data, file_name=file_name, mime=mime, key=f"dl_{key}")


def render():
    sess = get_session()
    reveal = st.session_state.get("reveal", False)
    res = load_results()

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Xuất dữ liệu phiên giám sát**")
            st.caption("Tín hiệu, điểm bất thường của cả 5 mô hình, cảnh báo và nhật ký sự cố của phần phiên đã chạy.")
            _prepared(
                "csv",
                "Chuẩn bị CSV",
                lambda: reports.signals_frame(sess).to_csv(index=False).encode("utf-8-sig"),
                "tin_hieu_phien.csv",
                "text/csv",
                "Tải CSV",
            )
            _prepared(
                "xlsx",
                "Chuẩn bị Excel",
                lambda: reports.excel_bytes(sess, res, reveal),
                "bao_cao_giam_sat.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "Tải Excel",
            )
            if not reveal:
                st.caption("Đáp án sự cố tự động vẫn đang được giấu trong tệp. Bật Hiện đáp án ở tab Nhật ký nếu cần.")
    with right:
        with st.container(border=True):
            st.markdown("**Xuất biểu đồ PNG**")
            st.caption("Ảnh xu hướng 4 kênh của phiên và ảnh so sánh các phương pháp từ thí nghiệm.")
            _prepared(
                "png_trend",
                "Chuẩn bị ảnh xu hướng",
                lambda: reports.trend_png(sess),
                "xu_huong_phien.png",
                "image/png",
                "Tải PNG xu hướng",
            )
            if res is not None:
                _prepared(
                    "png_cmp",
                    "Chuẩn bị ảnh so sánh",
                    lambda: reports.comparison_png(res),
                    "so_sanh_phuong_phap.png",
                    "image/png",
                    "Tải PNG so sánh",
                )
            else:
                st.caption("Chưa có kết quả thí nghiệm để vẽ ảnh so sánh.")

    with st.container(border=True):
        st.markdown("**Bản tóm tắt phiên (tự động)**")
        text = reports.session_summary(sess, reveal)
        shown = re.sub(
            r"^## ", "##### ", re.sub(r"^# ", "#### ", text, flags=re.M), flags=re.M
        )  # tiêu đề nhỏ hơn khi hiển thị
        st.markdown(shown)
        st.download_button(
            "Tải tóm tắt (.md)",
            data=text.encode("utf-8"),
            file_name="tom_tat_phien.md",
            mime="text/markdown",
            key="dl_summary",
        )
