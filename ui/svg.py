"""Vẽ SVG cho giao diện SCADA: đồng hồ kim, sơ đồ P&ID (ISA-5.1) và trend nhiều kênh."""

from __future__ import annotations

import math

import numpy as np

from core.config import CH, KEYS, SAMPLE_SECONDS

OK, WARN, ALARM, CYAN, VIOLET = "#22c55e", "#facc15", "#ef4444", "#22d3ee", "#e879f9"
MUTED, LINE = "#7a8aa6", "#1e2e4c"
STATE_COLOR = {0: OK, 1: WARN, 2: ALARM}


def _pt(cx, cy, a, r):
    rad = math.radians(a - 90)
    return cx + r * math.cos(rad), cy + r * math.sin(rad)


def _arc(cx, cy, a1, a2, r):
    x1, y1 = _pt(cx, cy, a1, r)
    x2, y2 = _pt(cx, cy, a2, r)
    return f"M{x1:.1f} {y1:.1f} A{r} {r} 0 {1 if a2 - a1 > 180 else 0} 1 {x2:.1f} {y2:.1f}"


# =========================================================================== đồng hồ kim
def gauge_svg(value: float, key: str, warn: float, alarm: float) -> str:
    ch = CH[key]
    cx, cy, r = 100, 108, 78

    def ang(v):
        v = min(ch.vmax, max(ch.vmin, v))
        return -135 + (v - ch.vmin) / (ch.vmax - ch.vmin) * 270

    aw, aa = ang(warn), ang(alarm)
    state = 2 if value >= alarm else 1 if value >= warn else 0
    needle_col = {0: CYAN, 1: WARN, 2: ALARM}[state]
    ticks = []
    for j in range(11):
        a = -135 + j * 27
        x1, y1 = _pt(cx, cy, a, r - 2)
        x2, y2 = _pt(cx, cy, a, r - (14 if j % 5 == 0 else 8))
        ticks.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#4a5b78" '
            f'stroke-width="{2 if j % 5 == 0 else 1}"/>'
        )
    nx, ny = _pt(cx, cy, ang(value), r - 22)
    mx, my = _pt(cx, cy, -135, r - 22)
    px, py = _pt(cx, cy, 135, r - 22)
    return (
        '<svg viewBox="0 0 200 130" width="100%" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{_arc(cx, cy, -135, 135, r)}" stroke="#16243d" stroke-width="12" fill="none" stroke-linecap="round"/>'
        f'<path d="{_arc(cx, cy, -135, aw, r)}" stroke="{OK}" stroke-width="12" fill="none"/>'
        f'<path d="{_arc(cx, cy, aw, aa, r)}" stroke="{WARN}" stroke-width="12" fill="none"/>'
        f'<path d="{_arc(cx, cy, aa, 135, r)}" stroke="{ALARM}" stroke-width="12" fill="none"/>'
        + "".join(ticks)
        + f'<text x="{mx:.1f}" y="{my + 14:.1f}" font-size="9" fill="{MUTED}" text-anchor="middle">{ch.vmin:g}</text>'
        f'<text x="{px:.1f}" y="{py + 14:.1f}" font-size="9" fill="{MUTED}" text-anchor="middle">{ch.vmax:g}</text>'
        f'<text x="100" y="{cy - 30}" font-size="10" fill="{MUTED}" text-anchor="middle">{ch.unit}</text>'
        f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{needle_col}" stroke-width="3" stroke-linecap="round"/>'
        f'<circle cx="{cx}" cy="{cy}" r="6" fill="{needle_col}"/><circle cx="{cx}" cy="{cy}" r="2.5" fill="#070d18"/>'
        "</svg>"
    )


def gauge_card(value: float, key: str, warn: float, alarm: float) -> str:
    ch = CH[key]
    state = 2 if value >= alarm else 1 if value >= warn else 0
    col = STATE_COLOR[state]
    return (
        f'<div class="pcard gauge"><div class="nm">{ch.tag} · {ch.name}</div>{gauge_svg(value, key, warn, alarm)}'
        f'<div class="vl" style="color:{col}">{value:.{ch.decimals}f}<small>{ch.unit}</small></div></div>'
    )


# =========================================================================== P&ID
def _bubble(cx, cy, label, num, color, value_txt, suspect):
    ring = (
        f'<circle cx="{cx}" cy="{cy}" r="27" fill="none" stroke="{VIOLET}" stroke-width="2" class="pulse"/>'
        if suspect
        else ""
    )
    return (
        ring + f'<circle cx="{cx}" cy="{cy}" r="20" fill="#0a1322" stroke="{color}" stroke-width="2"/>'
        f'<line x1="{cx - 20}" y1="{cy}" x2="{cx + 20}" y2="{cy}" stroke="{color}" stroke-width="1.5"/>'
        f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" font-size="10" font-weight="700" fill="#e2e8f0">{label}</text>'
        f'<text x="{cx}" y="{cy + 10}" text-anchor="middle" font-size="9" fill="{MUTED}">{num}</text>'
        f'<text x="{cx + 28}" y="{cy + 5}" font-size="13" font-weight="700" fill="{color}">{value_txt}</text>'
    )


def pid_svg(values: dict, states: dict, running: bool, model_state: int, suspect: str | None) -> str:
    """Sơ đồ quy trình: bể TK-101, bơm P-101 + động cơ, van XV-201, thiết bị đo LT/TT/PT/II."""
    tank_pct = min(100.0, max(0.0, values["LT"]))
    fill_h = tank_pct / 100.0 * 186
    fill_y = 308 - fill_h
    sus = suspect if model_state > 0 else None
    pump_col = ALARM if model_state == 2 else WARN if model_state == 1 else CYAN
    flow_cls = "flow" if running else "flow off"
    state_txt = "ĐANG CHẠY" if running else "DỪNG"
    state_col = OK if running else MUTED

    def vt(k):
        return f"{values[k]:.{CH[k].decimals}f} {CH[k].unit}"

    return (
        '<svg viewBox="0 0 760 372" width="100%" xmlns="http://www.w3.org/2000/svg">'
        # bể đệm
        '<rect x="40" y="120" width="120" height="190" rx="4" fill="#0a1322" stroke="#64748b" stroke-width="2"/>'
        f'<rect x="42" y="{fill_y:.1f}" width="116" height="{fill_h:.1f}" fill="rgba(34,211,238,.22)"/>'
        '<text x="100" y="334" text-anchor="middle" font-size="13" font-weight="700" fill="#e2e8f0">TK-101</text>'
        f'<text x="100" y="350" text-anchor="middle" font-size="11" fill="{MUTED}">Bể đệm</text>'
        # đường hút
        '<path class="pipe" d="M160 270 H296"/>'
        # đường xả + dòng chảy
        '<path class="pipe" d="M364 270 H560 V140 H700"/>'
        f'<path class="{flow_cls}" d="M364 270 H560 V140 H700"/>'
        '<path class="pipe" d="M160 270 H296" opacity="0"/>'
        # bơm
        f'<circle cx="330" cy="270" r="34" fill="#0a1322" stroke="{pump_col}" stroke-width="2.5"/>'
        f'<polygon points="316,254 316,286 348,270" fill="{pump_col}" opacity=".9"/>'
        '<line x1="330" y1="304" x2="330" y2="312" stroke="#64748b" stroke-width="2"/>'
        '<rect x="310" y="312" width="40" height="22" rx="4" fill="#0a1322" stroke="#64748b" stroke-width="2"/>'
        '<text x="330" y="328" text-anchor="middle" font-size="12" font-weight="700" fill="#e2e8f0">M</text>'
        f'<text x="330" y="356" text-anchor="middle" font-size="12" font-weight="700" fill="#e2e8f0">P-101 · '
        f'<tspan fill="{state_col}">{state_txt}</tspan></text>'
        # van XV-201 (bowtie)
        f'<polygon points="436,260 436,280 450,270" fill="{OK}" stroke="{OK}"/>'
        f'<polygon points="464,260 464,280 450,270" fill="{OK}" stroke="{OK}"/>'
        f'<line x1="450" y1="270" x2="450" y2="244" stroke="{OK}" stroke-width="2"/>'
        f'<line x1="440" y1="244" x2="460" y2="244" stroke="{OK}" stroke-width="2"/>'
        f'<text x="450" y="232" text-anchor="middle" font-size="11" fill="{MUTED}">XV-201</text>'
        # thiết bị đo (bong bóng ISA-5.1)
        '<line x1="100" y1="98" x2="100" y2="120" stroke="#64748b" stroke-width="1.5"/>'
        + _bubble(100, 78, "LT", "101", STATE_COLOR[states["LT"]], vt("LT"), sus == "LT")
        + '<line x1="330" y1="206" x2="330" y2="236" stroke="#64748b" stroke-width="1.5"/>'
        + _bubble(330, 186, "TT", "101", STATE_COLOR[states["TT"]], vt("TT"), sus == "TT")
        + '<line x1="620" y1="112" x2="620" y2="140" stroke="#64748b" stroke-width="1.5"/>'
        + _bubble(620, 92, "PT", "101", STATE_COLOR[states["PT"]], vt("PT"), sus == "PT")
        + '<line x1="350" y1="323" x2="392" y2="323" stroke="#64748b" stroke-width="1.5"/>'
        + _bubble(412, 323, "II", "101", STATE_COLOR[states["II"]], vt("II"), sus == "II")
        + "</svg>"
    )


# =========================================================================== trend
VIEW_RANGE = {"PT": (3.0, 9.0), "TT": (30.0, 80.0), "LT": (0.0, 100.0), "II": (10.0, 45.0)}


def _runs(mask: np.ndarray):
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def trend_svg(sess, window: int, reveal: bool = False) -> str:
    """Trend 4 kênh xếp chồng: ngưỡng vàng/đỏ, vùng cảnh báo mô hình, trục thời gian."""
    W, H, left, right, top = 1100, 440, 190, 130, 6
    band = (H - 34) / 4
    hi = sess.pos + 1
    lo = max(0, hi - window)
    n = hi - lo
    inner = W - left - right
    xs_full = left + (np.arange(lo, hi) - (hi - window)) / max(window - 1, 1) * inner

    out = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#070d18;border-radius:8px">'
    ]
    states = sess.model_state_hist[lo:hi]
    for b, key in enumerate(KEYS):
        ch = CH[key]
        y0 = top + b * band
        y1 = y0 + band - 8
        vals = sess.X[lo:hi, b]
        vlo, vhi = VIEW_RANGE[key]
        vlo, vhi = min(vlo, float(vals.min()) - 0.05 * (vhi - vlo)), max(vhi, float(vals.max()) + 0.05 * (vhi - vlo))
        w, a = sess.limits[key]

        def yy(v, y0=y0, y1=y1, vlo=vlo, vhi=vhi):
            return y1 - (min(max(v, vlo), vhi) - vlo) / (vhi - vlo) * (y1 - y0)

        out.append(
            f'<rect x="{left}" y="{y0:.1f}" width="{inner}" height="{y1 - y0:.1f}" fill="#0a1322" stroke="{LINE}"/>'
        )
        for level, col in ((1, WARN), (2, ALARM)):  # vùng cảnh báo của mô hình
            for s, e in _runs(states >= level):
                xa, xb = xs_full[s], xs_full[min(e, n) - 1]
                out.append(
                    f'<rect x="{xa:.1f}" y="{y0:.1f}" width="{max(xb - xa, 1.5):.1f}" height="{y1 - y0:.1f}" '
                    f'fill="{col}" opacity="0.13"/>'
                )
        if reveal:  # đáp án thật: thanh tím dưới đáy
            for ev in sess.events:
                if ev["is_fault"] and ev["end"] > lo and ev["start"] < hi:
                    xa = left + (max(ev["start"], lo) - (hi - window)) / max(window - 1, 1) * inner
                    xb = left + (min(ev["end"], hi) - (hi - window)) / max(window - 1, 1) * inner
                    out.append(
                        f'<rect x="{xa:.1f}" y="{y1 - 5:.1f}" width="{max(xb - xa, 1.5):.1f}" height="5" '
                        f'fill="{VIOLET}" opacity="0.85"/>'
                    )
        for lim, col in ((w, WARN), (a, ALARM)):
            if vlo <= lim <= vhi:
                out.append(
                    f'<line x1="{left}" y1="{yy(lim):.1f}" x2="{left + inner}" y2="{yy(lim):.1f}" '
                    f'stroke="{col}" stroke-dasharray="5 4" opacity="0.75"/>'
                )
        idx = np.arange(n)
        if n > 420:  # giảm điểm vẽ cho nhẹ
            idx = np.unique(np.linspace(0, n - 1, 420).astype(int))
        pts = " ".join(f"{xs_full[i]:.1f},{yy(vals[i]):.1f}" for i in idx)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{CYAN}" stroke-width="1.6" stroke-linejoin="round"/>')
        cur = float(vals[-1])
        st = 2 if cur >= a else 1 if cur >= w else 0
        out.append(
            f'<text x="10" y="{y0 + 18:.1f}" font-size="12" font-weight="700" fill="#e2e8f0">{ch.tag} {ch.name}</text>'
        )
        out.append(f'<text x="10" y="{y0 + 34:.1f}" font-size="11" fill="{MUTED}">{ch.unit}</text>')
        out.append(
            f'<text x="{left - 6}" y="{y0 + 12:.1f}" font-size="10" fill="{MUTED}" text-anchor="end">{vhi:.3g}</text>'
        )
        out.append(
            f'<text x="{left - 6}" y="{y1 - 2:.1f}" font-size="10" fill="{MUTED}" text-anchor="end">{vlo:.3g}</text>'
        )
        out.append(
            f'<text x="{left + inner + 14}" y="{y0 + 30:.1f}" font-size="21" font-weight="700" '
            f'fill="{STATE_COLOR[st]}">{cur:.{ch.decimals}f}</text>'
        )
        out.append(
            f'<text x="{left + inner + 14}" y="{y0 + 48:.1f}" font-size="11" fill="{MUTED}">ngưỡng {w:g} / {a:g}</text>'
        )
    # trục thời gian
    yb = H - 24
    out.append(f'<line x1="{left}" y1="{yb}" x2="{left + inner}" y2="{yb}" stroke="#4a5b78"/>')
    for k in range(7):
        frac = k / 6
        idx_abs = (hi - window) + frac * (window - 1)
        x = left + frac * inner
        sec = max(0, int(idx_abs * SAMPLE_SECONDS))
        out.append(f'<line x1="{x:.1f}" y1="{yb}" x2="{x:.1f}" y2="{yb + 4}" stroke="#4a5b78"/>')
        out.append(
            f'<text x="{x:.1f}" y="{yb + 17}" font-size="11" fill="{MUTED}" text-anchor="middle">'
            f"T+{sec // 3600:02d}:{sec % 3600 // 60:02d}</text>"
        )
    out.append("</svg>")
    return "".join(out)
