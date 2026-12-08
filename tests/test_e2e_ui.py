"""Kiểm thử giao diện bằng trình duyệt thật (Playwright + Chromium).

Chạy riêng:  python -m pytest -m e2e -q
Server Streamlit được khởi động tự động ở cổng 8602 và tắt sau khi xong.
Ảnh chụp từng tab được lưu vào thư mục results/e2e để xem lại.
"""

import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright  # noqa: E402

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parent.parent
PORT = 8602
URL = f"http://127.0.0.1:{PORT}/"
SHOTS = ROOT / "results" / "e2e"


@pytest.fixture(scope="module")
def server():
    SHOTS.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(PORT),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            if urllib.request.urlopen(URL + "_stcore/health", timeout=2).read() == b"ok":
                break
        except Exception:
            time.sleep(1)
    else:
        proc.kill()
        pytest.fail("Server Streamlit không khởi động được")
    yield URL
    proc.kill()


@pytest.fixture(scope="module")
def page(server):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1500, "height": 1000}, accept_downloads=True)
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
        pg.goto(server)
        pg.get_by_text("Giám sát bơm xuất P-101").first.wait_for(timeout=60000)
        pg.errors = errors
        yield pg
        browser.close()


def no_exception(page):
    assert page.locator('[data-testid="stException"]').count() == 0, page.locator(
        '[data-testid="stException"]'
    ).first.inner_text()


def goto_tab(page, name):
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(700)
    no_exception(page)


def shot(page, name):
    page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=True)


def data_time(page) -> str:
    return re.search(r"T\+\d\d:\d\d:\d\d", page.locator(".banner").first.inner_text()).group(0)


def test_loads_with_logo_and_all_tabs(page):
    no_exception(page)
    for name in ["Giám sát SCADA", "Tùy chỉnh", "Phân tích", "Báo cáo", "Nhật ký", "Danh mục sự cố"]:
        expect(page.get_by_role("tab", name=name)).to_be_visible()
    logo = page.locator(".hdr img")
    assert logo.count() == 1
    assert logo.evaluate("el => el.naturalWidth") > 100  # logo UTH đã tải thật
    hdr = page.locator(".hdr").inner_text()
    assert "Trí tuệ Nhân tạo Nâng cao" in hdr and "Đề tài thạc sĩ" not in hdr
    assert "60×" in hdr  # tốc độ mặc định 60×


def test_scada_renders_widgets(page):
    goto_tab(page, "Giám sát SCADA")
    page.wait_for_selector(".gauge svg", timeout=20000)
    assert page.locator(".gauge svg").count() == 4  # 4 đồng hồ kim
    html = page.content()
    for tag in ["PT-101", "TT-101", "LT-101", "II-101", "TK-101", "P-101", "XV-201"]:
        assert tag in html, tag
    assert page.locator("svg polyline").count() >= 4  # 4 đường trend
    shot(page, "01_scada")


def test_scada_is_live_and_pausable(page):
    goto_tab(page, "Giám sát SCADA")
    t1 = data_time(page)
    page.wait_for_timeout(3500)
    t2 = data_time(page)
    assert t2 > t1, (t1, t2)  # thời gian dữ liệu chạy
    page.get_by_role("button", name="Tạm dừng").click()
    page.wait_for_timeout(1500)
    t3 = data_time(page)
    page.wait_for_timeout(2500)
    assert data_time(page) == t3  # tạm dừng thì đứng yên
    page.get_by_role("button", name="Chạy").first.click()
    page.wait_for_timeout(2500)
    assert data_time(page) > t3
    no_exception(page)


def test_speed_buttons_change_speed(page):
    goto_tab(page, "Giám sát SCADA")
    page.get_by_role("button", name="60×").click()
    page.wait_for_timeout(1500)
    assert "60×" in page.locator(".hdr").inner_text()
    t1 = data_time(page)
    page.wait_for_timeout(3000)
    h = lambda s: int(s[2:4]) * 3600 + int(s[5:7]) * 60 + int(s[8:10])  # noqa: E731
    assert h(data_time(page)) - h(t1) >= 120  # 60×: 3 giây thực ≈ 180 giây dữ liệu
    no_exception(page)


def _pick(page, label, option):
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label)
    box.click()
    page.get_by_role("option", name=option).click()
    page.wait_for_timeout(500)


def test_list_mode_inject_raises_model_alarm(page):
    goto_tab(page, "Tùy chỉnh")
    page.get_by_text("Chọn từ danh sách", exact=True).click()  # đổi chế độ trước để dừng chèn tự động
    page.wait_for_timeout(500)
    page.get_by_role("button", name="Tạo phiên mới").click()  # phiên sạch, không có sự cố tự động chiếm chỗ
    expect(page.get_by_text("Đã tạo phiên mới")).to_be_visible(timeout=15000)
    page.wait_for_timeout(800)
    _pick(page, "Loại sự cố", "Van nghẹt / đóng một phần")
    page.get_by_role("button", name="Chèn sự cố").click()
    t0 = time.time()  # bắt đầu đo từ lúc bấm Chèn sự cố
    expect(page.get_by_text("Đã chèn sự cố")).to_be_visible(timeout=10000)
    shot(page, "02_custom_list")
    no_exception(page)
    goto_tab(page, "Giám sát SCADA")
    page.wait_for_selector("text=Mô hình", timeout=60000)
    deadline = t0 + 45
    while time.time() < deadline:  # chờ báo động do mô hình
        if page.locator("table.t td", has_text="Bất thường").count() > 0:
            break
        page.wait_for_timeout(250)
    else:
        pytest.fail("Mô hình không phát cảnh báo bất thường sau khi chèn sự cố Van nghẹt")
    elapsed = time.time() - t0
    print(f"\n[đo thật] từ lúc bấm Chèn sự cố đến cảnh báo của mô hình: {elapsed:.1f} giây")
    assert elapsed <= 20, f"chế độ trình diễn phải có cảnh báo trong ~20 giây, thực tế {elapsed:.1f}"
    shot(page, "03_scada_alarm")
    no_exception(page)


def test_auto_mode_first_fault_appears_within_seconds(page):
    goto_tab(page, "Tùy chỉnh")
    page.get_by_text("Tự động (nhãn được giấu)", exact=True).click()
    page.wait_for_timeout(500)
    page.get_by_role("button", name="Tạo phiên mới").click()
    expect(page.get_by_text("Đã tạo phiên mới")).to_be_visible(timeout=15000)
    t0 = time.time()
    goto_tab(page, "Nhật ký")
    deadline = t0 + 30
    while time.time() < deadline:
        if page.locator("table.t:visible tbody tr", has_text="Tự động").count() > 0:
            break
        page.wait_for_timeout(500)
    else:
        pytest.fail("chế độ tự động không chèn sự cố đầu tiên trong 30 giây")
    elapsed = time.time() - t0
    print(f"\n[đo thật] sự cố tự động đầu tiên xuất hiện sau: {elapsed:.1f} giây")
    assert elapsed <= 25
    row = page.locator("table.t:visible tbody tr", has_text="Tự động").first.inner_text()
    assert "ẩn" in row  # nhãn vẫn được giấu
    no_exception(page)


def test_demo_mode_controls(page):
    goto_tab(page, "Tùy chỉnh")
    expect(page.locator("strong", has_text="Chế độ trình diễn")).to_be_visible()
    page.get_by_text("Tự động (nhãn được giấu)", exact=True).click()
    page.wait_for_timeout(600)
    expect(
        page.get_by_text("Chèn sự cố tự động mỗi (giây thực)")
    ).to_be_visible()  # trình diễn bật: tính theo giây thực
    page.get_by_text("Sự cố xuất hiện ngay và hiện rõ nhanh").click()  # tắt trình diễn
    page.wait_for_timeout(1200)
    expect(
        page.get_by_text("Chèn sự cố ngẫu nhiên mỗi (phút dữ liệu)")
    ).to_be_visible()  # trở về tính theo phút dữ liệu
    no_exception(page)
    page.get_by_text("Sự cố xuất hiện ngay và hiện rõ nhanh").click()  # bật lại
    page.wait_for_timeout(1200)
    expect(page.get_by_text("Chèn sự cố tự động mỗi (giây thực)")).to_be_visible()
    goto_tab(page, "Giám sát SCADA")
    assert "Chế độ trình diễn" in page.locator(".banner").first.inner_text()
    no_exception(page)


def test_ack_alarms(page):
    goto_tab(page, "Giám sát SCADA")
    page.get_by_role("button", name="Xác nhận tất cả báo động").click()
    page.wait_for_timeout(1500)
    assert page.locator(".sev.ack", has_text="ĐÃ XÁC NHẬN").count() >= 1
    no_exception(page)


def test_insert_still_works_after_auto_mode_ran_for_a_long_time(page):
    """Lỗi người dùng gặp: chạy tự động một lúc rồi chèn từ danh sách thì báo 'Phiên không còn đủ thời gian'."""
    goto_tab(page, "Tùy chỉnh")
    page.get_by_text("Tự động (nhãn được giấu)", exact=True).click()
    page.wait_for_timeout(500)
    page.get_by_role("button", name="Tạo phiên mới").click()
    expect(page.get_by_text("Đã tạo phiên mới")).to_be_visible(timeout=15000)
    goto_tab(page, "Giám sát SCADA")
    page.get_by_role("button", name="60×").click()
    page.wait_for_timeout(25000)  # ~25 phút dữ liệu, trước đây đủ để lấp đầy phiên
    goto_tab(page, "Tùy chỉnh")
    page.get_by_text("Chọn từ danh sách", exact=True).click()
    page.wait_for_timeout(800)
    page.get_by_role("button", name="Chèn sự cố").click()
    expect(page.get_by_text("Đã chèn sự cố").last).to_be_visible(timeout=10000)
    assert page.get_by_text("Phiên không còn đủ thời gian").count() == 0
    no_exception(page)


def test_manual_mode_inserts_fault_with_limits(page):
    goto_tab(page, "Tùy chỉnh")
    page.get_by_role("button", name="Tạo phiên mới").click()  # phiên sạch, không còn sự cố chồng lấn
    expect(page.get_by_text("Đã tạo phiên mới")).to_be_visible(timeout=15000)
    page.get_by_text("Chỉnh tay", exact=True).click()
    page.wait_for_timeout(800)
    _pick(page, "Loại sự cố", "Cảm biến kẹt giá trị")
    expect(page.get_by_text("Kênh bị lỗi", exact=True).first).to_be_visible()
    page.get_by_role("button", name="Chèn sự cố").click()
    expect(page.get_by_text("Đã chèn sự cố").last).to_be_visible(timeout=10000)
    shot(page, "04_custom_manual")
    no_exception(page)


def test_auto_mode_panel(page):
    goto_tab(page, "Tùy chỉnh")
    page.get_by_text("Tự động (nhãn được giấu)", exact=True).click()
    page.wait_for_timeout(800)
    expect(page.get_by_text(re.compile(r"Chèn sự cố (tự động|ngẫu nhiên) mỗi"))).to_be_visible()
    no_exception(page)


def test_log_hides_then_reveals_auto_faults(page):
    goto_tab(page, "Giám sát SCADA")
    page.get_by_role("button", name="⚡ Sự cố ngẫu nhiên").click()
    page.wait_for_timeout(1500)
    goto_tab(page, "Nhật ký")
    expect(page.get_by_role("heading", name="Nhật ký sự cố")).to_be_visible()
    shot(page, "05_log_hidden")
    page.get_by_text("Hiện đáp án (loại sự cố của chế độ tự động)").click()
    page.wait_for_timeout(1200)
    shot(page, "06_log_revealed")
    no_exception(page)


def test_analysis_tab_has_real_results(page):
    goto_tab(page, "Phân tích")
    body = page.locator("body").inner_text()
    for text in [
        "So sánh các phương pháp",
        "Tỷ lệ phát hiện theo loại sự cố",
        "Theo kênh đo",
        "Độ trễ phát hiện",
        "Đường ROC",
        "Kiểm định thống kê",
        "Autoencoder Dense",
        "LSTM-Autoencoder",
        "Z-score",
    ]:
        assert text in body, text
    page.wait_for_selector(".vega-embed", timeout=20000)
    assert page.locator(".vega-embed").count() >= 2  # ROC + loss
    shot(page, "07_analysis")


def test_report_tab_downloads(page):
    goto_tab(page, "Báo cáo")
    for prep, dl, ext, min_size in [
        ("Chuẩn bị CSV", "Tải CSV", ".csv", 500),
        ("Chuẩn bị Excel", "Tải Excel", ".xlsx", 3000),
        ("Chuẩn bị ảnh xu hướng", "Tải PNG xu hướng", ".png", 5000),
        ("Chuẩn bị ảnh so sánh", "Tải PNG so sánh", ".png", 5000),
    ]:
        page.get_by_role("button", name=prep).click()
        btn = page.get_by_role("button", name=dl)
        btn.wait_for(timeout=30000)
        with page.expect_download() as d:
            btn.click()
        path = d.value.path()
        assert d.value.suggested_filename.endswith(ext)
        assert os.path.getsize(path) > min_size, (dl, os.path.getsize(path))
    assert "Tóm tắt phiên giám sát" in page.locator("body").inner_text()
    shot(page, "08_report")
    no_exception(page)


def test_catalog_has_17_faults(page):
    goto_tab(page, "Danh mục sự cố")
    rows = page.locator("table.t:visible").first.locator("tbody tr")
    assert rows.count() == 17
    assert "Xâm thực" in page.locator("body").inner_text()
    shot(page, "09_catalog")


def test_new_session_resets(page):
    goto_tab(page, "Tùy chỉnh")
    page.get_by_role("button", name="Tạo phiên mới").click()
    expect(page.get_by_text("Đã tạo phiên mới")).to_be_visible(timeout=15000)
    goto_tab(page, "Giám sát SCADA")
    page.wait_for_timeout(1500)
    t = data_time(page)  # phiên mới bắt đầu ở phút 60 (tốc độ cũ vẫn giữ)
    assert t.startswith("T+01:") and int(t[5:7]) < 10, t
    no_exception(page)


def test_no_browser_errors(page):
    real = [e for e in page.errors if "favicon" not in e.lower() and "manifest" not in e.lower()]
    assert real == [], real
