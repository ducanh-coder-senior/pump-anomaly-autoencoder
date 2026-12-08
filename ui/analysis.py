"""Tab Phân tích: 4 phần tách riêng (tổng thể, theo loại sự cố, theo kênh, độ trễ) + ROC + kiểm định."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from core.config import CH, MODEL_LABELS, MODEL_ORDER, MODEL_SHORT
from core.experiment import load_results, run_experiment, save_results
from core.faults import FAULT_IDS

from .common import esc, num, pct, pm, table

COLORS = {
    "zscore": "#94a3b8",
    "iforest": "#a78bfa",
    "autoencoder": "#22d3ee",
    "lstm_autoencoder": "#38bdf8",
    "autoencoder_rule": "#22c55e",
}


def _best(vals: list, higher: bool = True):
    clean = [(v, i) for i, v in enumerate(vals) if v is not None]
    if not clean:
        return None
    return (max if higher else min)(clean)[1]


def _mark(txt: str, on: bool) -> str:
    return f'<b style="color:#22d3ee">{esc(txt)}</b>' if on else esc(txt)


def _overview(res):
    M = res["methods"]
    cols = {
        "precision": ([M[n]["metrics"]["precision"]["mean"] for n in MODEL_ORDER], True),
        "recall": ([M[n]["metrics"]["recall"]["mean"] for n in MODEL_ORDER], True),
        "f1": ([M[n]["metrics"]["f1"]["mean"] for n in MODEL_ORDER], True),
        "auc": ([M[n]["metrics"]["auc"]["mean"] for n in MODEL_ORDER], True),
        "fpr": ([M[n]["metrics"]["fpr"]["mean"] for n in MODEL_ORDER], False),
        "ev": ([M[n]["event_detection"]["detected"] for n in MODEL_ORDER], True),
        "runs": ([M[n]["false_runs_per_day"]["mean"] for n in MODEL_ORDER], False),
        "lat": ([M[n]["latency_min"]["median"] for n in MODEL_ORDER], False),
    }
    best = {k: _best(v, h) for k, (v, h) in cols.items()}
    rows = []
    for i, n in enumerate(MODEL_ORDER):
        m = M[n]
        mt = m["metrics"]
        ed = m["event_detection"]
        rows.append(
            [
                esc(MODEL_LABELS[n]),
                _mark(pm(mt["precision"]), best["precision"] == i),
                _mark(pm(mt["recall"]), best["recall"] == i),
                _mark(pm(mt["f1"]), best["f1"] == i),
                _mark(pm(mt["auc"]), best["auc"] == i),
                _mark(pm(mt["fpr"], 4), best["fpr"] == i),
                _mark(
                    f"{ed['detected']}/{ed['total']} ({ed['detected'] / max(1, ed['total']) * 100:.0f}%)",
                    best["ev"] == i,
                ),
                _mark(pm(m["false_runs_per_day"], 1), best["runs"] == i),
                _mark(num(m["latency_min"]["median"], 1), best["lat"] == i),
                num(m["fit_seconds"], 1),
            ]
        )
    st.markdown(
        table(
            [
                "Phương pháp",
                "Precision",
                "Recall",
                "F1",
                "AUC",
                "Báo giả (FPR)",
                "Sự cố phát hiện",
                "Đợt báo giả/ngày",
                "Độ trễ trung vị (phút)",
                "Huấn luyện (s)",
            ],
            rows,
            num_cols=set(range(1, 10)),
            raw_cols=set(range(10)),
            row_classes=["main" if n == "autoencoder" else "" for n in MODEL_ORDER],
        ),
        unsafe_allow_html=True,
    )
    p = res["params"]
    st.caption(
        f"Trung bình ± độ lệch chuẩn qua {len(p['seeds'])} seed. Mỗi seed: {p['days']} ngày dữ liệu, "
        f"{p['events_per_seed']} sự kiện kiểm thử (16 sự cố + 1 đổi chế độ bình thường), "
        f"{p['test_windows']:,} cửa sổ kiểm thử trong đó {p['anomalous_windows']:,} cửa sổ có bất thường. "
        f"Cảnh báo chỉ phát khi có {p.get('confirm', 1)} cửa sổ liên tiếp vượt ngưỡng (giống ứng dụng SCADA) "
        "để loại các xung nhiễu ngắn. In đậm cyan là giá trị tốt nhất của cột. Precision, Recall, F1, FPR "
        "tính cấp cửa sổ (AUC tính trên điểm số thô); Sự cố phát hiện tính cấp sự kiện "
        "(có ít nhất một cảnh báo trong sự cố)."
    )


def _heat(res):
    rows = []
    for fid in FAULT_IDS:
        r = res["fault_matrix"][fid]
        cells = [esc(r["name"]), esc(r["group"])]
        for n in MODEL_ORDER:
            v = r["rates"][n]
            if v is None:
                cells.append("—")
                continue
            if r["is_fault"]:
                bg = f"rgba(34,211,238,{0.08 + 0.55 * v:.2f})"
            else:
                bg = f"rgba(239,68,68,{0.08 + 0.55 * v:.2f})"
            cells.append(
                f'<span style="display:block;background:{bg};border-radius:4px;padding:2px 0">{v * 100:.0f}%</span>'
            )
        rows.append(cells)
    st.markdown(
        table(
            ["Loại sự cố", "Nhóm"] + [MODEL_SHORT[n] for n in MODEL_ORDER],
            rows,
            num_cols=set(range(2, 7)),
            raw_cols=set(range(7)),
            cls="t",
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Mỗi ô là tỷ lệ số seed mà sự cố loại đó được phát hiện (cyan, càng đậm càng tốt). Hàng đổi chế độ "
        "vận hành là trường hợp BÌNH THƯỜNG: ô đỏ là tỷ lệ báo giả, càng nhạt càng tốt."
    )


def _by_channel(res):
    rows = []
    for k in ("PT", "TT", "LT", "II"):
        e = res["channel_table"][k]
        rows.append([f"{CH[k].tag} · {CH[k].name}", str(e["n"])] + [pct(e["rates"][n]) for n in MODEL_ORDER])
    st.markdown(
        table(["Kênh", "Số sự cố"] + [MODEL_SHORT[n] for n in MODEL_ORDER], rows, num_cols=set(range(1, 7))),
        unsafe_allow_html=True,
    )
    arow = []
    for n in MODEL_ORDER:
        a = res["methods"][n]["attribution"]
        arow.append("—" if not a else f"{a['correct']}/{a['total']} ({a['correct'] / max(1, a['total']) * 100:.0f}%)")
    st.markdown("**Khả năng chỉ ra kênh nghi ngờ** (kênh có mức bất thường lớn nhất thuộc nhóm kênh bị tác động thật)")
    st.markdown(table([MODEL_SHORT[n] for n in MODEL_ORDER], [arow], num_cols=set(range(5))), unsafe_allow_html=True)
    st.caption(
        "Sự cố thiết bị được gán cho kênh chính (ví dụ xâm thực → PT-101); sự cố cảm biến được gán cho kênh bị lỗi. "
        "Isolation Forest không cho điểm theo kênh nên không có chỉ số này."
    )


def _latency(res):
    rows = []
    for n in MODEL_ORDER:
        lat = res["methods"][n]["latency_min"]
        rows.append([MODEL_LABELS[n], num(lat["median"], 1), num(lat["p90"], 1), num(lat["max"], 1), str(lat["n"])])
    st.markdown(
        table(
            ["Phương pháp", "Trung vị (phút)", "P90 (phút)", "Lớn nhất (phút)", "Số sự cố đã phát hiện"],
            rows,
            num_cols={1, 2, 3, 4},
        ),
        unsafe_allow_html=True,
    )
    st.caption("Độ trễ là thời gian từ lúc sự cố bắt đầu đến cảnh báo đầu tiên. Cửa sổ 5 phút nên có độ trễ nền.")


def _roc(res):
    recs = []
    for n in MODEL_ORDER:
        r = res["methods"][n]["roc"]
        for f, t in zip(r["fpr"], r["tpr"]):
            recs.append({"Phương pháp": MODEL_SHORT[n], "FPR": f, "TPR": t})
    df = pd.DataFrame(recs)
    chart = (
        alt.Chart(df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("FPR:Q", title="Tỷ lệ báo giả (FPR)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("TPR:Q", title="Tỷ lệ phát hiện (TPR)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Phương pháp:N",
                scale=alt.Scale(domain=[MODEL_SHORT[n] for n in MODEL_ORDER], range=[COLORS[n] for n in MODEL_ORDER]),
            ),
        )
        .properties(height=320)
    )
    diag = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[4, 4], color="#64748b")
        .encode(x="x:Q", y="y:Q")
    )
    st.altair_chart(chart + diag, width="stretch")
    st.caption("Đường ROC trung bình qua các seed. Đường chéo là đoán ngẫu nhiên.")


def _loss(res):
    recs = []
    for n, lab in (("autoencoder", "AE"), ("lstm_autoencoder", "LSTM-AE")):
        for i, v in enumerate(res["loss"][n], start=1):
            recs.append({"Mô hình": lab, "Epoch": i, "Loss": v})
    chart = (
        alt.Chart(pd.DataFrame(recs))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Epoch:Q"),
            y=alt.Y("Loss:Q", scale=alt.Scale(type="log")),
            color=alt.Color("Mô hình:N", scale=alt.Scale(domain=["AE", "LSTM-AE"], range=["#22d3ee", "#38bdf8"])),
        )
        .properties(height=240)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Sai số tái tạo (MSE) trên dữ liệu huấn luyện giảm dần theo epoch (seed đầu tiên).")


def _tests(res):
    rows = []
    for t in res["tests"]:
        mc = t["mcnemar"]
        p = mc["p"]
        verdict = "khác biệt có ý nghĩa (p<0,05)" if p < 0.05 else "chưa đủ bằng chứng khác biệt"
        rows.append(
            [
                MODEL_LABELS[t["other"]],
                num(t["delta_f1"], 3),
                "—" if t["wilcoxon_p_f1"] is None else num(t["wilcoxon_p_f1"], 3),
                f"{mc['only_ref']} / {mc['only_other']}",
                num(p, 3),
                verdict,
            ]
        )
    st.markdown(
        table(
            [
                "So với Autoencoder",
                "ΔF1 (AE − khác)",
                "Wilcoxon p (F1)",
                "McNemar: chỉ AE / chỉ khác",
                "McNemar p",
                "Kết luận (sự kiện)",
            ],
            rows,
            num_cols={1, 2, 3, 4},
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "McNemar chính xác so sánh cặp trên cùng các sự cố (số sự cố chỉ AE bắt được / chỉ phương pháp kia bắt được). "
        "Wilcoxon trên F1 qua các seed cần nhiều seed mới đạt p<0,05 (với 5 seed, p nhỏ nhất là 0,0625). "
        "Cả hai chỉ là bằng chứng tham khảo, không thay thế phân tích định tính."
    )


def insights(res) -> list[str]:
    """Nhận xét tự động, mọi con số lấy từ kết quả thật."""
    M = res["methods"]
    out = []
    f1 = {n: M[n]["metrics"]["f1"]["mean"] for n in MODEL_ORDER}
    fpr = {n: M[n]["metrics"]["fpr"]["mean"] for n in MODEL_ORDER}
    ev = {n: M[n]["event_detection"]["detected"] / max(1, M[n]["event_detection"]["total"]) for n in MODEL_ORDER}
    bf, bp, be = max(f1, key=f1.get), min(fpr, key=fpr.get), max(ev, key=ev.get)
    out.append(
        f"F1 cấp cửa sổ cao nhất: {MODEL_LABELS[bf]} ({f1[bf]:.3f}). Báo giả thấp nhất: "
        f"{MODEL_LABELS[bp]} ({fpr[bp] * 100:.2f}%). Phát hiện nhiều sự cố nhất: {MODEL_LABELS[be]} "
        f"({ev[be] * 100:.0f}% số sự kiện)."
    )
    ae, z = M["autoencoder"], M["zscore"]
    out.append(
        f"Autoencoder báo giả {ae['metrics']['fpr']['mean'] * 100:.2f}% so với Z-score "
        f"{z['metrics']['fpr']['mean'] * 100:.2f}% và bắt {ae['event_detection']['detected']}/"
        f"{ae['event_detection']['total']} sự cố so với {z['event_detection']['detected']}/"
        f"{z['event_detection']['total']}: nhờ học quan hệ giữa các kênh nên ít cảnh báo nhầm hơn mà vẫn phát hiện nhiều hơn."
    )
    fm = res["fault_matrix"]
    real = [
        (fm[f]["rates"]["autoencoder"], fm[f]["name"])
        for f in FAULT_IDS
        if fm[f]["is_fault"] and fm[f]["rates"]["autoencoder"] is not None
    ]
    weak = sorted(real)[:3]
    if weak and weak[0][0] < 1.0:
        out.append("Loại sự cố Autoencoder bắt kém nhất: " + "; ".join(f"{n} ({v * 100:.0f}%)" for v, n in weak) + ".")
    s_ae, s_h = fm["sensor_stuck"]["rates"]["autoencoder"], fm["sensor_stuck"]["rates"]["autoencoder_rule"]
    if s_ae is not None and s_h is not None:
        out.append(
            f"Cảm biến kẹt giá trị: Autoencoder phát hiện {s_ae * 100:.0f}% còn Autoencoder + luật kẹt "
            f"{s_h * 100:.0f}%. Tín hiệu đứng yên trông 'mượt' nên sai số tái tạo không tăng, luật đứng yên bù được điểm yếu này."
        )
    nf = ae["normal_false_alarm"]
    out.append(
        f"Đổi chế độ vận hành bình thường: Autoencoder báo giả {nf['flagged']}/{nf['total']} lần "
        f"(Z-score {z['normal_false_alarm']['flagged']}/{z['normal_false_alarm']['total']})."
    )
    return out


def _rerun():
    with st.expander("Chạy lại thí nghiệm"):
        n_seeds = st.slider("Số seed", 1, 5, 5, key="exp_seeds")
        fast = st.checkbox("Chế độ nhanh (huấn luyện ít epoch, chỉ để thử)", key="exp_fast")
        st.caption("Mất khoảng 2-3 phút với 5 seed đầy đủ. Kết quả mới sẽ ghi đè kết quả hiện có.")
        if st.button("Bắt đầu chạy", key="exp_go", type="primary"):
            bar = st.progress(0.0, text="Đang bắt đầu...")
            res = run_experiment(
                seeds=tuple(range(1, n_seeds + 1)),
                fast=fast,
                progress=lambda i, n, m: bar.progress(min(1.0, i / n), text=m),
            )
            save_results(res)
            bar.progress(1.0, text="Hoàn tất")
            st.rerun()


def render():
    res = load_results()
    if res is None:
        st.warning("Chưa có kết quả thí nghiệm. Mở mục 'Chạy lại thí nghiệm' bên dưới để tạo.")
        _rerun()
        return
    st.markdown("#### 1 · So sánh các phương pháp (tổng thể)")
    _overview(res)
    st.markdown("#### 2 · Tỷ lệ phát hiện theo loại sự cố")
    _heat(res)
    st.markdown("#### 3 · Theo kênh đo")
    _by_channel(res)
    st.markdown("#### 4 · Độ trễ phát hiện")
    _latency(res)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 5 · Đường ROC")
        _roc(res)
    with c2:
        st.markdown("#### 6 · Quá trình huấn luyện")
        _loss(res)
    st.markdown("#### 7 · Kiểm định thống kê (tham chiếu: Autoencoder)")
    _tests(res)
    st.markdown("#### 8 · Nhận xét tự động")
    for line in insights(res):
        st.markdown(f"- {line}")
    _rerun()
