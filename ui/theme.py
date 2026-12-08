"""Chủ đề giao diện SCADA (nền tối kiểu ISA-101) và phần đầu trang có logo UTH."""

from __future__ import annotations

import base64
from functools import lru_cache

from core.config import ASSET_DIR

CSS = """
<style>
:root{--bg:#070d18;--panel:#0f1a2e;--panel2:#132240;--line:#1e2e4c;--text:#e2e8f0;--muted:#7a8aa6;
      --cyan:#22d3ee;--ok:#22c55e;--warn:#facc15;--alarm:#ef4444;--pipe:#4b5f7d;--violet:#e879f9}
.stApp{background:var(--bg);color:var(--text)}
header[data-testid="stHeader"]{background:transparent;height:2.2rem}
.block-container{padding-top:1rem;padding-bottom:2rem;max-width:1500px}
#MainMenu,footer{visibility:hidden}
/* ---------- tiêu đề ---------- */
.hdr{display:flex;align-items:center;gap:18px;padding:12px 20px;margin-bottom:6px;border:1px solid var(--line);
     border-radius:10px;background:linear-gradient(90deg,#0a1322,#0f1d35);position:relative;flex-wrap:wrap}
.hdr::after{content:"";position:absolute;left:12px;right:12px;bottom:-1px;height:2px;
     background:linear-gradient(90deg,transparent,var(--cyan),transparent);opacity:.55}
.hdr img{height:44px;filter:drop-shadow(0 0 10px rgba(34,211,238,.18))}
.hdr .div{width:1px;height:38px;background:var(--line)}
.hdr h1{margin:0;padding:0;font-size:15px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;white-space:nowrap}
.hdr .sub{font-size:12px;color:var(--muted);margin-top:2px}
.hdr .chips{margin-left:auto;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.chip{font-size:12px;padding:5px 10px;border:1px solid var(--line);border-radius:6px;background:var(--panel);
      color:var(--muted);white-space:nowrap}
.chip b{color:var(--text);font-weight:600}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ok);margin-right:6px;box-shadow:0 0 8px var(--ok)}
/* ---------- thẻ ---------- */
.pcard{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-width:0}
.pcard h4{margin:0 0 8px;font-size:12px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.08em}
.gauge{text-align:center}
.gauge .nm{font-size:12px;color:var(--muted);text-align:left}
.gauge .vl{font-size:26px;font-weight:700;font-variant-numeric:tabular-nums;margin-top:-6px}
.gauge .vl small{font-size:13px;color:var(--muted);font-weight:500;margin-left:4px}
svg text{font-family:"Segoe UI",system-ui,sans-serif}
.pipe{stroke:var(--pipe);stroke-width:7;fill:none}
.flow{stroke:#38bdf8;stroke-width:3;fill:none;stroke-dasharray:8 10;animation:flow 1.1s linear infinite}
.flow.off{animation:none;opacity:0}
@keyframes flow{to{stroke-dashoffset:-36}}
.pulse{animation:pulse 1.2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:.25}50%{opacity:1}}
/* ---------- bảng ---------- */
table.t{width:100%;border-collapse:collapse;font-size:13px}
table.t th,table.t td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line)}
table.t th{color:var(--muted);font-weight:600;font-size:12px}
table.t td.n,table.t th.n{text-align:right;font-variant-numeric:tabular-nums}
table.t td.c{text-align:center;font-variant-numeric:tabular-nums;font-weight:600}
table.t tr.best td.hl{color:var(--cyan);font-weight:700}
table.t tr.main td:first-child{color:var(--cyan);font-weight:700}
.sev{padding:2px 8px;border-radius:5px;font-size:11px;font-weight:700;letter-spacing:.05em;white-space:nowrap}
.sev.yellow{background:rgba(250,204,21,.14);color:var(--warn)}
.sev.red{background:rgba(239,68,68,.16);color:var(--alarm)}
.sev.ok{background:rgba(34,197,94,.14);color:var(--ok)}
.sev.ack{background:#1a2740;color:var(--muted)}
.banner{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:2px 0 10px}
.muted{color:var(--muted);font-size:12.5px;line-height:1.5}
.status-ok{color:var(--ok)}.status-warn{color:var(--warn)}.status-alarm{color:var(--alarm)}
/* ---------- thành phần Streamlit ---------- */
div[data-testid="stTabs"] button[role="tab"]{color:var(--muted);font-weight:600}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--cyan)}
div.stButton>button,div.stDownloadButton>button{border:1px solid var(--cyan);color:var(--cyan);background:transparent;
     border-radius:6px;font-weight:600}
div.stButton>button:hover,div.stDownloadButton>button:hover{background:var(--cyan);color:#041018;border-color:var(--cyan)}
div.stButton>button[kind="primary"]{background:var(--cyan);color:#041018}
section[data-testid="stSidebar"]{display:none}
</style>
"""


@lru_cache(maxsize=1)
def logo_b64() -> str:
    p = ASSET_DIR / "logo.png"
    return base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else ""


def header_html(mode_label: str, speed: float) -> str:
    logo = logo_b64()
    img = f'<img src="data:image/png;base64,{logo}" alt="Logo UTH"/><div class="div"></div>' if logo else ""
    return (
        f'<div class="hdr">{img}'
        "<div><h1>Giám sát bơm xuất P-101</h1>"
        '<div class="sub">Phát hiện bất thường bằng Autoencoder · Trí tuệ Nhân tạo Nâng cao · Dữ liệu mô phỏng</div></div>'
        '<div class="chips"><span class="chip"><span class="dot"></span><b>ONLINE</b></span>'
        f'<span class="chip">Chế độ: <b>{mode_label}</b></span>'
        f'<span class="chip">Tốc độ: <b>{speed:g}×</b></span></div></div>'
    )
