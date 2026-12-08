"""Xuất báo cáo: CSV, Excel, biểu đồ PNG và bản tóm tắt tự động bằng tiếng Việt."""

from __future__ import annotations

import io

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import CH, KEYS, MODEL_LABELS, MODEL_ORDER, MODEL_SHORT, SAMPLE_SECONDS  # noqa: E402
from .session import Session, fmt_time  # noqa: E402

BG, FG, GRID = "#0b1424", "#e2e8f0", "#1e2e4c"


# ---------------------------------------------------------------- bảng dữ liệu
def signals_frame(sess: Session) -> pd.DataFrame:
    """Tín hiệu và điểm bất thường chuẩn hóa của phần phiên đã chạy (đến thời điểm hiện tại)."""
    k = sess.pos + 1
    df = pd.DataFrame({"mau": np.arange(k), "thoi_gian": [fmt_time(i) for i in range(k)]})
    for c, key in enumerate(KEYS):
        df[f"{CH[key].tag} ({CH[key].unit})"] = sess.X[:k, c].round(4)
    for name in MODEL_ORDER:
        df[f"diem_{name}"] = sess.norm_scores(name)[:k].round(4)
    df["trang_thai_mo_hinh"] = sess.model_state_hist[:k]
    return df


def alarms_frame(sess: Session) -> pd.DataFrame:
    rows = [
        {
            "thoi_gian": a["time"],
            "the": a["tag"],
            "muc": "Đỏ" if a["level"] == "red" else "Vàng",
            "nguon": a["source"],
            "thong_diep": a["message"],
            "da_xac_nhan": a["acked"],
        }
        for a in sess.alarms
    ]
    return pd.DataFrame(rows, columns=["thoi_gian", "the", "muc", "nguon", "thong_diep", "da_xac_nhan"])


def events_frame(sess: Session, reveal: bool) -> pd.DataFrame:
    return pd.DataFrame(sess.log_rows(reveal))


def metrics_frame(res: dict) -> pd.DataFrame:
    """Bảng chỉ số tổng hợp của thí nghiệm nhiều seed."""
    rows = []
    for name in MODEL_ORDER:
        m = res["methods"][name]
        mt = m["metrics"]
        ed = m["event_detection"]
        rows.append(
            {
                "Phương pháp": MODEL_LABELS[name],
                "Precision": mt["precision"]["mean"],
                "Precision (độ lệch)": mt["precision"]["std"],
                "Recall": mt["recall"]["mean"],
                "Recall (độ lệch)": mt["recall"]["std"],
                "F1": mt["f1"]["mean"],
                "F1 (độ lệch)": mt["f1"]["std"],
                "AUC": mt["auc"]["mean"],
                "Báo giả (FPR)": mt["fpr"]["mean"],
                "Sự kiện phát hiện": f"{ed['detected']}/{ed['total']}",
                "Đợt báo giả/ngày": m["false_runs_per_day"]["mean"],
                "Độ trễ trung vị (phút)": m["latency_min"]["median"],
                "Thời gian huấn luyện (s)": m["fit_seconds"],
            }
        )
    return pd.DataFrame(rows)


def fault_matrix_frame(res: dict) -> pd.DataFrame:
    rows = []
    for row in res["fault_matrix"].values():
        r = {"Loại sự cố": row["name"], "Nhóm": row["group"]}
        for name in MODEL_ORDER:
            r[MODEL_SHORT[name]] = row["rates"][name]
        rows.append(r)
    return pd.DataFrame(rows)


def excel_bytes(sess: Session | None, res: dict | None, reveal: bool) -> bytes:
    """Excel nhiều sheet: tín hiệu, cảnh báo, sự cố của phiên; chỉ số và ma trận của thí nghiệm."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        if sess is not None:
            signals_frame(sess).to_excel(xw, sheet_name="Tín hiệu", index=False)
            alarms_frame(sess).to_excel(xw, sheet_name="Cảnh báo", index=False)
            events_frame(sess, reveal).to_excel(xw, sheet_name="Sự cố", index=False)
        if res is not None:
            metrics_frame(res).to_excel(xw, sheet_name="Chỉ số", index=False)
            fault_matrix_frame(res).to_excel(xw, sheet_name="Ma trận sự cố", index=False)
        if sess is None and res is None:
            pd.DataFrame({"thong_bao": ["Chưa có dữ liệu để xuất"]}).to_excel(xw, sheet_name="Trống", index=False)
    return buf.getvalue()


# ---------------------------------------------------------------- biểu đồ PNG
def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6)


def trend_png(sess: Session, window_samples: int = 720) -> bytes:
    """Ảnh PNG xu hướng 4 kênh kèm vùng cảnh báo mô hình."""
    hi = sess.pos + 1
    lo = max(0, hi - window_samples)
    t = np.arange(lo, hi) * SAMPLE_SECONDS / 3600.0
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, facecolor=BG)
    for ax, (c, key) in zip(axes, enumerate(KEYS)):
        ch = CH[key]
        _style(ax)
        ax.plot(t, sess.X[lo:hi, c], color="#22d3ee", linewidth=1.1)
        w, a = sess.limits[key]
        ax.axhline(w, color="#facc15", linestyle="--", linewidth=0.9)
        ax.axhline(a, color="#ef4444", linestyle="--", linewidth=0.9)
        st = sess.model_state_hist[lo:hi]
        for level, col in ((1, "#facc15"), (2, "#ef4444")):
            ax.fill_between(t, 0, 1, where=st >= level, color=col, alpha=0.12, transform=ax.get_xaxis_transform())
        ax.set_ylabel(f"{ch.tag}\n{ch.unit}", color=FG, fontsize=8)
    axes[-1].set_xlabel("Thời gian dữ liệu (giờ)", color=FG, fontsize=9)
    fig.suptitle(f"Xu hướng 4 kênh · mô hình: {MODEL_LABELS[sess.model]}", color=FG, fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def comparison_png(res: dict) -> bytes:
    """Ảnh PNG so sánh F1, báo giả và tỷ lệ phát hiện sự kiện giữa các phương pháp."""
    names = MODEL_ORDER
    labels = [MODEL_SHORT[n] for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor=BG)
    series = [
        (
            "F1 (cấp cửa sổ)",
            [res["methods"][n]["metrics"]["f1"]["mean"] for n in names],
            [res["methods"][n]["metrics"]["f1"]["std"] for n in names],
        ),
        (
            "Tỷ lệ báo giả (FPR)",
            [res["methods"][n]["metrics"]["fpr"]["mean"] for n in names],
            [res["methods"][n]["metrics"]["fpr"]["std"] for n in names],
        ),
        (
            "Tỷ lệ phát hiện sự kiện",
            [
                res["methods"][n]["event_detection"]["detected"] / max(1, res["methods"][n]["event_detection"]["total"])
                for n in names
            ],
            None,
        ),
    ]
    for ax, (title, vals, err) in zip(axes, series):
        _style(ax)
        ax.bar(
            labels, vals, yerr=err, color=["#64748b", "#64748b", "#22d3ee", "#38bdf8", "#22c55e"], ecolor=FG, capsize=3
        )
        ax.set_title(title, color=FG, fontsize=10)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------- tóm tắt
def session_summary(sess: Session, reveal: bool) -> str:
    """Bản tóm tắt phiên giám sát bằng tiếng Việt, mọi con số đều lấy từ phiên thật."""
    cur_t = fmt_time(sess.pos)
    red = sum(a["level"] == "red" for a in sess.alarms)
    yel = sum(a["level"] == "yellow" for a in sess.alarms)
    by_model = sum(a["source"] == "Mô hình" for a in sess.alarms)
    by_value = sum(a["source"] == "Giá trị" for a in sess.alarms)
    rows = sess.log_rows(reveal=True)
    real = [r for r in rows if r["is_fault"]]
    normal = [r for r in rows if r["is_fault"] is False]
    lines = [
        "# Tóm tắt phiên giám sát bơm xuất P-101",
        "",
        f"- Thời gian dữ liệu đã chạy: {cur_t} (tốc độ phát lại {sess.speed:g}×, seed {sess.seed}).",
        f"- Mô hình phát hiện đang dùng: {MODEL_LABELS[sess.model]}.",
        (
            "- Chế độ trình diễn: BẬT (sự cố tăng dần đạt độ lớn đầy đủ sau "
            f"{sess.demo_onset_min} phút dữ liệu, nên độ trễ ngắn hơn thí nghiệm 5 seed)."
            if sess.demo
            else "- Chế độ trình diễn: tắt (sự cố theo kịch bản gốc)."
        ),
        f"- Tổng số báo động: {len(sess.alarms)} ({red} đỏ, {yel} vàng); "
        f"{by_model} do mô hình, {by_value} do giá trị vượt ngưỡng.",
        f"- Số sự cố đã xảy ra: {len(real)}; số lần đổi chế độ vận hành bình thường: {len(normal)}.",
    ]
    if reveal or all(r["mode"] != "auto" for r in sess.log_rows(True)):
        pass
    done = [r for r in real if r["status"] == "đã kết thúc"]
    detected = [r for r in done if r["latency_min"] is not None]
    if done:
        lat = [r["latency_min"] for r in detected]
        lines.append(
            f"- Sự cố đã kết thúc: {len(done)}; được mô hình cảnh báo: {len(detected)}"
            + (f"; độ trễ trung vị {np.median(lat):.1f} phút." if lat else ".")
        )
    ev = sess.evaluate_so_far()
    lines += ["", "## So sánh các mô hình trên phần dữ liệu đã chạy", ""]
    for name in MODEL_ORDER:
        e = ev[name]
        lat = "—" if e["median_latency_min"] is None else f"{e['median_latency_min']:.1f} phút"
        lines.append(
            f"- {MODEL_LABELS[name]}: phát hiện {e['detected']}/{e['total']} sự cố, "
            f"báo giả trên sự kiện bình thường {e['false_alarms_on_normal']}, độ trễ trung vị {lat}."
        )
    if not reveal and any(r["mode"] == "auto" for r in rows):
        lines += ["", "_Lưu ý: loại sự cố tự động đang được giấu. Bấm Hiện đáp án trong tab Nhật ký để xem._"]
    return "\n".join(lines)
