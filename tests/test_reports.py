"""Kiểm thử xuất báo cáo: CSV/Excel/PNG và bản tóm tắt."""

import io

import openpyxl
import pytest

from core import reports
from core.experiment import load_results
from core.faults import FaultRequest
from core.session import Session


@pytest.fixture()
def played(fast_bundle):
    s = Session(fast_bundle, hours=8, seed=4, speed=60)
    s.auto_on = False
    s.add_fault(FaultRequest("valve_blockage", s.pos + 60, 600, 1.0, mode="list"))
    s.advance(60.0)
    return s


def test_signals_frame_columns_and_length(played):
    df = reports.signals_frame(played)
    assert len(df) == played.pos + 1
    assert {"PT-101 (bar)", "TT-101 (°C)", "LT-101 (%)", "II-101 (A)", "diem_autoencoder"} <= set(df.columns)


def test_excel_has_expected_sheets_with_data(played):
    res = load_results()
    wb = openpyxl.load_workbook(io.BytesIO(reports.excel_bytes(played, res, reveal=True)))
    assert {"Tín hiệu", "Cảnh báo", "Sự cố"} <= set(wb.sheetnames)
    assert wb["Tín hiệu"].max_row == played.pos + 2
    if res is not None:
        assert {"Chỉ số", "Ma trận sự cố"} <= set(wb.sheetnames)


def test_excel_works_without_results_and_session():
    wb = openpyxl.load_workbook(io.BytesIO(reports.excel_bytes(None, None, False)))
    assert wb.sheetnames == ["Trống"]


def test_png_exports_are_valid_images(played):
    png = reports.trend_png(played)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000
    res = load_results()
    if res is not None:
        assert reports.comparison_png(res)[:8] == b"\x89PNG\r\n\x1a\n"


def test_summary_mentions_real_numbers_and_respects_reveal(played):
    text = reports.session_summary(played, reveal=False)
    assert "Tóm tắt phiên giám sát" in text and f"seed {played.seed}" in text
    assert "Van nghẹt" not in text  # tên sự cố không bị lộ trong tóm tắt
    for name in ("Z-score", "Isolation Forest", "Autoencoder", "LSTM"):
        assert name in text
