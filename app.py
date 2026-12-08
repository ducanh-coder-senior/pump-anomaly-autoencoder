"""Giám sát bơm xuất P-101 bằng Autoencoder: điểm vào của ứng dụng Streamlit.

Chạy:  python -m streamlit run app.py
"""

import streamlit as st

from ui import analysis, custom, log_catalog, report, scada
from ui.common import MODE_LABEL, get_bundle, get_session
from ui.theme import CSS, header_html

st.set_page_config(
    page_title="Giám sát bơm xuất P-101 · UTH", page_icon="🛢️", layout="wide", initial_sidebar_state="collapsed"
)
st.markdown(CSS, unsafe_allow_html=True)

get_bundle()  # nạp mô hình (cache), chỉ chậm ở lần đầu
sess = get_session()
st.markdown(header_html(MODE_LABEL[sess.mode], sess.speed), unsafe_allow_html=True)

tabs = st.tabs(["Giám sát SCADA", "Tùy chỉnh", "Phân tích", "Báo cáo", "Nhật ký", "Danh mục sự cố"])
with tabs[0]:
    scada.render()
with tabs[1]:
    custom.render()
with tabs[2]:
    analysis.render()
with tabs[3]:
    report.render()
with tabs[4]:
    log_catalog.render_log()
with tabs[5]:
    log_catalog.render_catalog()
