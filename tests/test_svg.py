"""Kiểm thử các hàm vẽ SVG: phải là XML hợp lệ, không chứa NaN, phản ánh đúng trạng thái."""

import xml.etree.ElementTree as ET

import pytest

from core.config import KEYS
from core.faults import FaultRequest
from core.session import Session
from ui.svg import gauge_card, gauge_svg, pid_svg, trend_svg


def parse(svg: str):
    return ET.fromstring(svg)  # ném lỗi nếu XML không hợp lệ


@pytest.mark.parametrize(
    "key,value", [("PT", 0.0), ("PT", 6.0), ("PT", 20.0), ("TT", 75.0), ("LT", 100.0), ("II", -3.0)]
)
def test_gauge_valid_for_any_value(key, value):
    svg = gauge_svg(value, key, 6.8, 7.4)
    parse(svg)
    assert "nan" not in svg.lower()


def test_gauge_needle_color_follows_state():
    assert "#22d3ee" in gauge_svg(6.0, "PT", 6.8, 7.4)  # bình thường: cyan
    assert "#facc15" in gauge_svg(7.0, "PT", 6.8, 7.4)  # vàng
    assert "#ef4444" in gauge_svg(7.6, "PT", 6.8, 7.4)  # đỏ
    assert "6.00" in gauge_card(6.0, "PT", 6.8, 7.4)


def test_pid_valid_and_marks_suspect_only_when_model_alarms():
    vals = {"PT": 6.0, "TT": 45.0, "LT": 60.0, "II": 29.0}
    st = {k: 0 for k in KEYS}
    ok = pid_svg(vals, st, True, 0, "PT")
    parse(ok)
    assert "pulse" not in ok  # chưa báo thì không đánh dấu nghi ngờ
    alarm = pid_svg(vals, st, True, 1, "TT")
    parse(alarm)
    assert alarm.count('class="pulse"') == 1
    assert 'class="flow off"' in pid_svg(vals, st, False, 0, None)  # bơm dừng thì tắt dòng chảy


def test_pid_tank_level_clamped():
    for lv in (-10.0, 0.0, 100.0, 150.0):
        svg = pid_svg({"PT": 6, "TT": 45, "LT": lv, "II": 29}, {k: 0 for k in KEYS}, True, 0, None)
        parse(svg)
        assert "nan" not in svg.lower()


def test_trend_valid_for_all_windows_and_reveal(fast_bundle):
    s = Session(fast_bundle, hours=8, seed=2, speed=60)
    s.auto_on = False
    s.add_fault(FaultRequest("valve_blockage", s.pos + 60, 600, 1.0, mode="list"))
    s.advance(60.0)
    for window in (180, 720, 2160):
        for reveal in (False, True):
            svg = trend_svg(s, window, reveal)
            parse(svg)
            assert "nan" not in svg.lower() and svg.count("<polyline") == 4
    assert "#e879f9" in trend_svg(s, 720, True) and "#e879f9" not in trend_svg(s, 720, False)  # đáp án chỉ hiện khi bật
