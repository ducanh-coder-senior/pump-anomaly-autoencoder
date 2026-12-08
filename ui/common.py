"""Tiện ích dùng chung của giao diện: bảng HTML, nạp bundle, quản lý phiên."""

from __future__ import annotations

import html

import streamlit as st

from core.config import DEFAULT_MODEL
from core.session import Session
from core.training import load_or_train_bundle

HOURS_DEFAULT, SEED_DEFAULT = 24, 42


@st.cache_resource(show_spinner="Đang nạp mô hình đã huấn luyện (nếu chưa có sẽ huấn luyện, mất 1-2 phút)...")
def get_bundle():
    return load_or_train_bundle()


def get_session() -> Session:
    if "sess" not in st.session_state:
        st.session_state["sess"] = Session(get_bundle(), hours=HOURS_DEFAULT, seed=SEED_DEFAULT, model=DEFAULT_MODEL)
        st.session_state["reveal"] = False
    return st.session_state["sess"]


def new_session(hours: int | None = None, seed: int | None = None) -> Session:
    """Tạo phiên mới, giữ nguyên các cài đặt người dùng đã chỉnh."""
    old: Session | None = st.session_state.get("sess")
    s = Session(
        get_bundle(),
        hours=hours or (old.hours if old else HOURS_DEFAULT),
        seed=seed if seed is not None else (old.seed if old else SEED_DEFAULT),
        model=old.model if old else DEFAULT_MODEL,
        speed=old.speed if old else 60.0,
    )
    if old:
        s.limits = {k: list(v) for k, v in old.limits.items()}
        s.yellow_norm, s.red_norm = old.yellow_norm, old.red_norm
        s.auto_on, s.auto_interval_min, s.mode = old.auto_on, old.auto_interval_min, old.mode
        s.auto_max_minutes = old.auto_max_minutes
        s.auto_every_s = old.auto_every_s
        s.demo, s.demo_onset_min, s.start_delay_s = old.demo, old.demo_onset_min, old.start_delay_s
        s.reset_auto_timer()
    st.session_state["sess"] = s
    st.session_state["reveal"] = False
    return s


MODE_LABEL = {"auto": "Tự động", "manual": "Chỉnh tay", "list": "Danh sách"}


def esc(x) -> str:
    return html.escape(str(x))


def table(
    headers: list[str],
    rows: list[list],
    num_cols: set[int] | None = None,
    row_classes: list[str] | None = None,
    raw_cols: set[int] | None = None,
    cls: str = "t",
) -> str:
    """Bảng HTML theo chủ đề SCADA. Cột trong raw_cols được chèn nguyên văn (đã là HTML an toàn)."""
    num_cols, raw_cols = num_cols or set(), raw_cols or set()
    head = "".join(f'<th class="{"n" if i in num_cols else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = []
    for r, row in enumerate(rows):
        rc = f' class="{row_classes[r]}"' if row_classes and row_classes[r] else ""
        cells = "".join(
            f'<td class="{"n" if i in num_cols else ""}">{c if i in raw_cols else esc(c)}</td>'
            for i, c in enumerate(row)
        )
        body.append(f"<tr{rc}>{cells}</tr>")
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def pct(v, digits: int = 0) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def num(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def pm(d: dict, digits: int = 3) -> str:
    """Định dạng trung bình ± độ lệch chuẩn."""
    if not d or d.get("mean") is None:
        return "—"
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"
