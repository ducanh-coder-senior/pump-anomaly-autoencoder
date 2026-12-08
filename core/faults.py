"""Danh mục 17 loại sự cố và bộ tiêm sự cố vào tín hiệu.

16 sự cố thật (8 thiết bị + 8 cảm biến) và 1 trường hợp BÌNH THƯỜNG
(đổi chế độ vận hành) dùng để đo tỷ lệ báo động giả.

Quy ước:
  - severity (độ lớn) nằm trong [0.05, 1.0]; 1.0 là biên độ vật lý tối đa của loại đó.
  - duration và start tính bằng SỐ MẪU (1 mẫu = 10 giây).
  - sensor=True: người dùng chọn kênh bị lỗi. Với sự cố thiết bị, kênh bị tác động cố định.
Mọi giá trị đều bị giới hạn ở mức hợp lý, vượt thì validate_request trả về lỗi tiếng Việt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CH, IDX, KEYS, SAMPLES_PER_MIN, WINDOW
from .simulator import LOAD_GAIN, LOAD_LEVELS, lag

SEV_MIN, SEV_MAX = 0.05, 1.0


@dataclass(frozen=True)
class FaultSpec:
    id: str
    name: str
    group: str  # "Thiết bị" | "Cảm biến" | "Bình thường"
    description: str  # dấu hiệu nhận biết
    max_effect: str  # mô tả độ lớn tối đa (để hiện trong danh mục)
    primary: str | None  # kênh chính (để chấm khả năng chỉ ra kênh); None = chọn khi tạo
    dur_min: int  # phút
    dur_max: int  # phút
    is_fault: bool = True
    sensor: bool = False


FAULTS: tuple[FaultSpec, ...] = (
    # ------------------------------------------------------------ thiết bị
    FaultSpec(
        "cavitation",
        "Xâm thực (cavitation)",
        "Thiết bị",
        "Áp suất xả dao động nhanh, biên độ tăng, áp suất tụt; dòng điện dao động",
        "Áp suất tụt tới 0,8 bar, dao động tới 0,6 bar; dòng điện dao động tới 2,8 A",
        "PT",
        20,
        90,
    ),
    FaultSpec(
        "bearing_wear",
        "Mòn ổ trục",
        "Thiết bị",
        "Nhiệt độ ổ trục tăng chậm theo nhiều giờ, dòng điện nhích lên",
        "Nhiệt độ tăng tới 22 °C, dòng điện tăng tới 2 A",
        "TT",
        240,
        480,
    ),
    FaultSpec(
        "lubrication_loss",
        "Mất bôi trơn ổ trục",
        "Thiết bị",
        "Nhiệt độ ổ trục tăng nhanh và dao động từng đợt",
        "Nhiệt độ tăng tới 28 °C, dòng điện tăng tới 2,5 A",
        "TT",
        30,
        90,
    ),
    FaultSpec(
        "valve_blockage",
        "Van nghẹt / đóng một phần",
        "Thiết bị",
        "Áp suất xả tăng bậc, dòng điện giảm",
        "Áp suất tăng tới 2,2 bar, dòng điện giảm tới 4 A",
        "PT",
        30,
        120,
    ),
    FaultSpec(
        "suction_starvation",
        "Hút khan (mức bể thấp)",
        "Thiết bị",
        "Mức bể giảm sâu, áp suất tụt và dao động, dòng điện dao động",
        "Mức giảm tới 45 %, áp suất tụt tới 1,5 bar",
        "LT",
        20,
        60,
    ),
    FaultSpec(
        "impeller_degradation",
        "Suy giảm hiệu suất cánh bơm",
        "Thiết bị",
        "Áp suất xả giảm dần, dòng điện và nhiệt độ tăng nhẹ",
        "Áp suất giảm tới 1,5 bar, dòng điện tăng tới 3 A, nhiệt độ tăng tới 3 °C",
        "PT",
        120,
        360,
    ),
    FaultSpec(
        "pipe_leak",
        "Rò rỉ đường ống",
        "Thiết bị",
        "Áp suất giảm dần, mức bể giảm, nhiệt độ không đổi",
        "Áp suất giảm tới 1,2 bar, mức giảm tới 8 %",
        "PT",
        120,
        360,
    ),
    FaultSpec(
        "cooling_failure",
        "Quá nhiệt do mất làm mát",
        "Thiết bị",
        "Nhiệt độ ổ trục tăng liên tục và ngày càng dao động",
        "Nhiệt độ tăng tới 35 °C",
        "TT",
        30,
        120,
    ),
    # ------------------------------------------------------------ cảm biến
    FaultSpec(
        "sensor_stuck",
        "Cảm biến kẹt giá trị",
        "Cảm biến",
        "Giá trị đứng yên tuyệt đối, không còn nhiễu",
        "Giữ nguyên giá trị tại thời điểm bắt đầu",
        None,
        30,
        180,
        sensor=True,
    ),
    FaultSpec(
        "sensor_drift",
        "Cảm biến trôi",
        "Cảm biến",
        "Sai lệch tăng dần theo thời gian",
        "Lệch tối đa 8 % dải đo (ví dụ áp suất 1,2 bar)",
        None,
        120,
        360,
        sensor=True,
    ),
    FaultSpec(
        "sensor_offset",
        "Cảm biến lệch cố định",
        "Cảm biến",
        "Lệch một mức không đổi ngay từ lúc bắt đầu",
        "Lệch tối đa 6 % dải đo",
        None,
        60,
        240,
        sensor=True,
    ),
    FaultSpec(
        "sensor_gain",
        "Cảm biến sai hệ số (gain)",
        "Cảm biến",
        "Đo sai tỷ lệ, lệch nhiều hơn khi giá trị lớn",
        "Sai hệ số tối đa ±20 %",
        None,
        60,
        240,
        sensor=True,
    ),
    FaultSpec(
        "sensor_spikes",
        "Nhiễu đột biến",
        "Cảm biến",
        "Các xung nhiễu ngắn, biên độ lớn xuất hiện rải rác",
        "Xung tối đa 25 % dải đo, xác suất tối đa 10 % số mẫu",
        None,
        30,
        120,
        sensor=True,
    ),
    FaultSpec(
        "sensor_dropout",
        "Mất tín hiệu",
        "Cảm biến",
        "Giá trị rơi về 0 trong một khoảng",
        "Giá trị về 0",
        None,
        10,
        60,
        sensor=True,
    ),
    FaultSpec(
        "sensor_saturation",
        "Cảm biến bão hòa",
        "Cảm biến",
        "Giá trị bị chặn phẳng ở một mức tối đa",
        "Chặn ở mức trung bình + 0,5 độ lệch chuẩn",
        None,
        60,
        240,
        sensor=True,
    ),
    FaultSpec(
        "sensor_lag",
        "Cảm biến phản hồi chậm",
        "Cảm biến",
        "Giá trị trễ và mượt hơn thực tế, đáp ứng thay đổi chậm",
        "Hằng số thời gian tới 30 phút",
        None,
        60,
        240,
        sensor=True,
    ),
    # ------------------------------------------------------------ bình thường
    FaultSpec(
        "regime_change",
        "Đổi chế độ vận hành (BÌNH THƯỜNG)",
        "Bình thường",
        "Tải bơm đổi, các kênh cùng dịch chuyển nhất quán. KHÔNG phải sự cố",
        "Tải chuyển sang mức khác trong dải vận hành bình thường 0,70-1,00",
        None,
        60,
        240,
        is_fault=False,
    ),
)
FAULT_BY_ID = {f.id: f for f in FAULTS}

# các kênh bị tác động thật sự bởi từng sự cố thiết bị (dùng để chấm khả năng chỉ ra kênh nghi ngờ)
AFFECTED = {
    "cavitation": ["PT", "II"],
    "bearing_wear": ["TT", "II"],
    "lubrication_loss": ["TT", "II"],
    "valve_blockage": ["PT", "II"],
    "suction_starvation": ["LT", "PT", "II"],
    "impeller_degradation": ["PT", "II", "TT"],
    "pipe_leak": ["PT", "LT", "II"],
    "cooling_failure": ["TT", "II"],
    "regime_change": ["PT", "TT", "LT", "II"],
}
FAULT_IDS = tuple(f.id for f in FAULTS)
REAL_FAULT_IDS = tuple(f.id for f in FAULTS if f.is_fault)


@dataclass
class FaultRequest:
    """Yêu cầu chèn một sự cố vào tín hiệu."""

    fault_id: str
    start: int  # chỉ số mẫu bắt đầu
    duration: int  # số mẫu
    severity: float = 0.7
    channel: str | None = None  # chỉ dùng cho sự cố cảm biến (khóa PT/TT/LT/II)
    sign: int = 1  # +1 tăng, -1 giảm
    mode: str = "auto"  # auto | manual | list | test
    note: dict = field(default_factory=dict)
    # Chế độ trình diễn: số mẫu để sự cố tăng dần đạt độ lớn đầy đủ (None = hình dạng gốc, dùng cho thí nghiệm)
    onset: int | None = None

    @property
    def end(self) -> int:
        return self.start + self.duration


# ----------------------------------------------------------------- kiểm tra
def duration_limits_samples(fault_id: str) -> tuple[int, int]:
    f = FAULT_BY_ID[fault_id]
    return f.dur_min * SAMPLES_PER_MIN, f.dur_max * SAMPLES_PER_MIN


def validate_request(req: FaultRequest, n_total: int) -> list[str]:
    """Trả về danh sách lỗi (tiếng Việt). Rỗng nghĩa là hợp lệ."""
    errs: list[str] = []
    spec = FAULT_BY_ID.get(req.fault_id)
    if spec is None:
        return [f"Loại sự cố không tồn tại: {req.fault_id}"]
    if not (SEV_MIN <= req.severity <= SEV_MAX):
        errs.append(f"Độ lớn phải nằm trong khoảng {SEV_MIN} đến {SEV_MAX}.")
    lo, hi = duration_limits_samples(req.fault_id)
    if not (lo <= req.duration <= hi):
        errs.append(f"Thời lượng phải từ {spec.dur_min} đến {spec.dur_max} phút cho loại này.")
    if req.start < WINDOW:
        errs.append(f"Thời điểm bắt đầu phải sau {WINDOW} mẫu đầu tiên của phiên.")
    if req.start + req.duration > n_total:
        errs.append("Sự cố vượt quá độ dài dữ liệu của phiên.")
    if spec.sensor and req.channel not in KEYS:
        errs.append("Sự cố cảm biến cần chọn một kênh hợp lệ (PT, TT, LT hoặc II).")
    if req.sign not in (-1, 1):
        errs.append("Hướng sự cố phải là +1 (tăng) hoặc -1 (giảm).")
    if req.onset is not None and req.onset < 1:
        errs.append("Thời gian để sự cố đạt độ lớn đầy đủ phải ít nhất 1 mẫu.")
    return errs


# ------------------------------------------------------------- hình dạng
def _ramp(n: int, frac: float) -> np.ndarray:
    """Đường dốc lên 0 -> 1 trong frac đầu của thời lượng, sau đó giữ 1."""
    k = max(2, int(n * frac))
    env = np.ones(n)
    env[:k] = np.linspace(0.0, 1.0, k)
    return env


def _lin(n: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def _ramp_abs(n: int, k: int) -> np.ndarray:
    """Đường dốc lên 0 -> 1 trong đúng k mẫu đầu, sau đó giữ 1 (dùng cho chế độ trình diễn)."""
    k = min(max(2, int(k)), n)
    env = np.ones(n)
    env[:k] = np.linspace(0.0, 1.0, k)
    return env


def _regime_delta(X: np.ndarray, s: int, e: int, sev: float, sign: int) -> None:
    """Đổi chế độ vận hành BÌNH THƯỜNG: tải chuyển sang một mức khác trong dải vận hành hợp lệ
    (0,70-1,00), các kênh dịch nhất quán và có quán tính. Độ lớn là phần trăm quãng đường tới mức đích.

    Mức tải hiện tại được ước lượng từ dòng điện (II = 14 + 17 * tải). sign > 0 ưu tiên chuyển lên mức cao
    nhất còn lại, sign < 0 chuyển xuống mức thấp nhất; nếu hết chỗ thì đi hướng ngược lại.
    Vì luôn nằm trong dải đã học nên đây KHÔNG phải bất thường."""
    n_tot = X.shape[0]
    n = e - s
    load0 = float(
        np.clip(np.mean((X[max(0, s - 30) : s, IDX["II"]] - 14.0) / 17.0), min(LOAD_LEVELS), max(LOAD_LEVELS))
    )
    levels = np.array(LOAD_LEVELS)
    ups, downs = levels[levels > load0 + 0.04], levels[levels < load0 - 0.04]
    if sign > 0:
        target = ups.max() if len(ups) else (downs.min() if len(downs) else load0)
    else:
        target = downs.min() if len(downs) else (ups.max() if len(ups) else load0)
    dL = sev * (target - load0)
    # Tải hiệu dụng bám theo bước nhảy với quán tính 12 phút (giống bộ mô phỏng), có đuôi 40 phút sau khi
    # kết thúc vì tải quay về mức cũ và nhiệt độ còn quán tính nhiệt.
    m = min(n + 40 * SAMPLES_PER_MIN, n_tot - s)
    box = np.zeros(m)
    box[: min(n, m)] = 1.0
    box[0] = 0.0
    dl = lag(box, 12 * 60) * dL
    for key in ("PT", "LT", "II"):  # liên kết vật lý giữa các kênh
        X[s : s + m, IDX[key]] += LOAD_GAIN[key] * dl
    X[s : s + m, IDX["TT"]] += LOAD_GAIN["TT"] * lag(dl, 30 * 60)  # nhiệt độ qua quán tính nhiệt 30 phút


# ------------------------------------------------------------------ áp dụng
def _apply(X: np.ndarray, req: FaultRequest, rng, ref: dict) -> None:
    """Sửa X tại chỗ theo sự cố req."""
    s, e, n, sev = req.start, req.end, req.duration, req.severity
    sl = slice(s, e)
    PT, TT, LT, II = IDX["PT"], IDX["TT"], IDX["LT"], IDX["II"]
    fid = req.fault_id
    ons = req.onset

    def ramp(frac: float) -> np.ndarray:
        """Dốc lên theo tỷ lệ thời lượng; với chế độ trình diễn thì không chậm hơn ons mẫu."""
        return _ramp(n, frac) if ons is None else _ramp_abs(n, min(max(2, int(n * frac)), ons))

    def gradual() -> np.ndarray:
        """Tăng dần suốt thời lượng; với chế độ trình diễn thì đạt độ lớn đầy đủ sau ons mẫu rồi giữ nguyên."""
        return _lin(n) if ons is None else _ramp_abs(n, ons)

    # ------------------------------------------------- sự cố thiết bị
    if fid == "cavitation":
        env = ramp(0.15)
        X[sl, PT] += -0.8 * sev * env + rng.normal(0, 0.10 + 0.50 * sev, n) * env
        X[sl, II] += rng.normal(0, 0.3 + 2.5 * sev, n) * env
    elif fid == "bearing_wear":
        lin = gradual()
        X[sl, TT] += 22.0 * sev * lin
        X[sl, II] += 2.0 * sev * lin
    elif fid == "lubrication_loss":
        env = ramp(0.25)
        burst = 0.85 + 0.15 * np.sin(2 * np.pi * np.arange(n) / 48.0)
        X[sl, TT] += 28.0 * sev * env * burst
        X[sl, II] += 2.5 * sev * env
    elif fid == "valve_blockage":
        env = ramp(0.05)
        X[sl, PT] += 2.2 * sev * env
        X[sl, II] -= 4.0 * sev * env
    elif fid == "suction_starvation":
        lin = gradual()
        X[sl, LT] -= 45.0 * sev * lin
        X[sl, PT] += -1.5 * sev * lin + rng.normal(0, 0.2 * sev, n) * lin
        X[sl, II] += rng.normal(0, 1.5 * sev, n) * lin - 2.0 * sev * lin
    elif fid == "impeller_degradation":
        lin = gradual()
        X[sl, PT] -= 1.5 * sev * lin
        X[sl, II] += 3.0 * sev * lin
        X[sl, TT] += 3.0 * sev * lin
    elif fid == "pipe_leak":
        lin = gradual()
        X[sl, PT] -= 1.2 * sev * lin
        X[sl, LT] -= 8.0 * sev * lin
        X[sl, II] += 1.0 * sev * lin
    elif fid == "cooling_failure":
        lin = gradual()
        X[sl, TT] += 35.0 * sev * lin**1.5 + rng.normal(0, 0.6 * sev, n) * lin
        X[sl, II] += 2.0 * sev * lin

    # ------------------------------------------------- sự cố cảm biến
    elif req.fault_id.startswith("sensor_"):
        c = IDX[req.channel]
        span, mean, std = ref["span"][c], ref["mean"][c], ref["std"][c]
        if fid == "sensor_stuck":
            X[sl, c] = X[s, c]
        elif fid == "sensor_drift":
            X[sl, c] += req.sign * 0.08 * span * sev * gradual()
        elif fid == "sensor_offset":
            X[sl, c] += req.sign * 0.06 * span * sev * ramp(0.02)
        elif fid == "sensor_gain":
            X[sl, c] *= 1.0 + req.sign * 0.20 * sev * ramp(0.05)
        elif fid == "sensor_spikes":
            hit = rng.random(n) < (0.03 + 0.07 * sev)
            amp = (0.05 + 0.20 * sev) * span * rng.choice([-1.0, 1.0], n)
            X[sl, c] += hit * amp
        elif fid == "sensor_dropout":
            X[sl, c] = 0.0
        elif fid == "sensor_saturation":
            k = 2.0 - 1.5 * sev
            if req.sign >= 0:
                X[sl, c] = np.minimum(X[sl, c], mean + k * std)
            else:
                X[sl, c] = np.maximum(X[sl, c], mean - k * std)
        elif fid == "sensor_lag":
            X[sl, c] = lag(X[sl, c], (2.0 + 28.0 * sev) * 60.0)

    # ------------------------------------------------- bình thường
    elif fid == "regime_change":
        _regime_delta(X, s, e, sev, req.sign)


def inject(X_clean: np.ndarray, requests: list[FaultRequest], ref: dict, seed: int = 0):
    """Chèn các sự cố vào tín hiệu sạch.

    Trả về (X, labels, events):
      X       tín hiệu sau khi chèn (đã chặn trong dải đo cảm biến)
      labels  mảng (n,), 1 = điểm bất thường THẬT (không tính sự kiện bình thường)
      events  danh sách sự kiện (dict) đầy đủ nhãn, dùng để chấm điểm và hiện đáp án
    """
    n_total = X_clean.shape[0]
    X = X_clean.copy()
    labels = np.zeros(n_total, dtype=np.int64)
    events: list[dict] = []
    rng = np.random.default_rng(seed)

    for k, req in enumerate(sorted(requests, key=lambda r: r.start), start=1):
        errs = validate_request(req, n_total)
        if errs:
            raise ValueError("; ".join(errs))
        spec = FAULT_BY_ID[req.fault_id]
        _apply(X, req, rng, ref)
        if spec.is_fault:
            labels[req.start : req.end] = 1
        ch_key = req.channel if spec.sensor else spec.primary
        events.append(
            {
                "id": req.note.get("id") or f"SC-{k:03d}",
                "fault_id": req.fault_id,
                "name": spec.name,
                "group": spec.group,
                "is_fault": spec.is_fault,
                "channel_key": ch_key,
                "channel": CH[ch_key].tag if ch_key else "—",
                "affected": AFFECTED.get(req.fault_id, [ch_key] if ch_key else []),
                "start": req.start,
                "end": req.end,
                "severity": round(float(req.severity), 3),
                "sign": req.sign,
                "mode": req.mode,
            }
        )

    for key, c in CH.items():  # chặn trong dải đo của cảm biến
        i = IDX[key]
        X[:, i] = np.clip(X[:, i], c.vmin, c.vmax)
    return X, labels, events


# ---------------------------------------------------------- tạo yêu cầu
def make_request(
    rng,
    n_total: int,
    earliest: int,
    *,
    fault_id: str | None = None,
    mode: str = "auto",
    allow_normal: bool = True,
    severity_range=(0.4, 1.0),
    start: int | None = None,
    max_start_delay: int | None = None,
    max_duration: int | None = None,
) -> FaultRequest | None:
    """Tạo một yêu cầu sự cố ngẫu nhiên hợp lệ. Trả về None nếu không đủ chỗ.

    max_start_delay: nếu có, sự cố bắt đầu trong khoảng [earliest, earliest + max_start_delay] mẫu
    (dùng cho chế độ tự động, để sự cố xuất hiện ngay sau lúc kích hoạt).
    max_duration: nếu có (mẫu), chỉ chọn loại có thời lượng tối thiểu không vượt giới hạn này và
    thời lượng không dài hơn giới hạn (chỉ áp dụng khi không chỉ định fault_id)."""
    if fault_id is None:
        pool = list(FAULTS) if allow_normal else [f for f in FAULTS if f.is_fault]
        if max_duration is not None:
            pool = [f for f in pool if f.dur_min * SAMPLES_PER_MIN <= max_duration]
            if not pool:
                return None
        weights = np.array([0.35 if not f.is_fault else 1.0 for f in pool])
        spec = pool[int(rng.choice(len(pool), p=weights / weights.sum()))]
    else:
        spec = FAULT_BY_ID[fault_id]
        max_duration = None
    lo, hi = duration_limits_samples(spec.id)
    if max_duration is not None:
        hi = min(hi, max_duration)
    room = n_total - earliest
    if room < lo:
        return None
    dur = int(rng.integers(lo, min(hi, room) + 1))
    if start is None:
        hi_start = n_total - dur
        if max_start_delay is not None:
            hi_start = min(hi_start, earliest + max_start_delay)
        t0 = int(rng.integers(earliest, hi_start + 1))
    else:
        t0 = start
    return FaultRequest(
        fault_id=spec.id,
        start=t0,
        duration=dur,
        severity=round(float(rng.uniform(*severity_range)), 3),
        channel=str(rng.choice(KEYS)) if spec.sensor else None,
        sign=int(rng.choice([-1, 1])),
        mode=mode,
    )


def build_test_schedule(rng, start: int, end: int, severity_range=(0.4, 1.0)) -> list[FaultRequest]:
    """Lịch kiểm thử: mỗi loại (17 loại) xuất hiện đúng một lần, xếp tuần tự không chồng lấn."""
    order = list(FAULTS)
    rng.shuffle(order)
    durs = []
    for f in order:
        lo, hi = duration_limits_samples(f.id)
        durs.append(int(rng.integers(lo, hi + 1)))
    avail = end - start
    margin = 8 * SAMPLES_PER_MIN * len(order)  # chừa tối thiểu 8 phút giữa các sự kiện
    if sum(durs) + margin > avail:  # co thời lượng nhưng không dưới mức tối thiểu
        scale = (avail - margin) / sum(durs)
        durs = [max(duration_limits_samples(f.id)[0], int(d * scale)) for f, d in zip(order, durs)]
    slack = avail - sum(durs)
    gaps = rng.dirichlet(np.ones(len(order) + 1)) * slack
    t = start + int(gaps[0])
    reqs = []
    for f, d, g in zip(order, durs, gaps[1:]):
        reqs.append(
            FaultRequest(
                fault_id=f.id,
                start=int(t),
                duration=int(d),
                severity=round(float(rng.uniform(*severity_range)), 3),
                channel=str(rng.choice(KEYS)) if f.sensor else None,
                sign=int(rng.choice([-1, 1])),
                mode="test",
            )
        )
        t += d + int(g)
    return reqs
