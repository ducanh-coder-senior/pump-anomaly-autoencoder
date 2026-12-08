"""Phiên giám sát realtime: phát lại dữ liệu mô phỏng, sinh cảnh báo, tự chèn sự cố.

Nguyên tắc:
  - Dữ liệu cả phiên được sinh trước; "thời gian thực" là con trỏ pos chạy dần theo tốc độ phát lại.
  - Sự cố được chèn vào PHẦN TƯƠNG LAI của dữ liệu (sau pos), nên lịch sử đã hiển thị không đổi.
  - Bộ phát hiện chỉ nhận tín hiệu X. Nhãn và loại sự cố nằm riêng trong events,
    chỉ hiện ra khi người dùng bấm "Hiện đáp án" (chế độ tự động).
"""

from __future__ import annotations

import numpy as np

from .config import (
    ALARM_CLEAR,
    ALARM_CONFIRM,
    CH,
    DEFAULT_MODEL,
    KEYS,
    MODEL_SHORT,
    RED_FACTOR,
    SAMPLE_SECONDS,
    SAMPLES_PER_HOUR,
    SAMPLES_PER_MIN,
    WINDOW,
)
from .detectors import DetectorBundle
from .evaluation import event_results
from .faults import FaultRequest, inject, make_request, validate_request
from .simulator import channel_reference, simulate_normal

START_POS = 6 * SAMPLES_PER_MIN * 10  # bắt đầu tại phút 60 để có sẵn lịch sử trên biểu đồ
CONFIRM = ALARM_CONFIRM  # số mẫu liên tiếp vượt ngưỡng mới báo (chống nhiễu)
CLEAR = ALARM_CLEAR  # số mẫu liên tiếp dưới ngưỡng mới coi là hết báo


def fmt_time(i: int) -> str:
    s = int(i * SAMPLE_SECONDS)
    return f"T+{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


class Session:
    def __init__(
        self, bundle: DetectorBundle, hours: int = 12, seed: int = 42, model: str = DEFAULT_MODEL, speed: float = 60.0
    ):
        self.bundle = bundle
        self.hours, self.seed, self.model = hours, seed, model
        self.n = hours * SAMPLES_PER_HOUR
        self.X_clean = simulate_normal(self.n, seed)
        self.ref = channel_reference(self.X_clean)

        self.requests: list[FaultRequest] = []
        self.counter = 0
        self.last_preempted = 0  # số sự cố đang chờ bị hủy ở lần chèn gần nhất
        self.rng = np.random.default_rng(seed + 7)

        # cài đặt người dùng chỉnh được
        self.speed = float(speed)
        self.limits = {k: [CH[k].warn, CH[k].alarm] for k in KEYS}  # giá trị cảnh báo theo kênh
        self.yellow_norm, self.red_norm = 1.0, RED_FACTOR  # độ nhạy mô hình
        self.auto_on, self.auto_interval_min = True, 5
        self.auto_max_minutes = 120  # thời lượng tối đa của sự cố tự động (loại dài hơn bị loại khỏi nhóm chọn)
        # Chế độ trình diễn: sự cố xuất hiện ngay và hiện rõ nhanh; chèn tự động tính theo giây THỰC.
        # Chỉ ảnh hưởng đến phiên giám sát, không ảnh hưởng thí nghiệm 5 seed ở tab Phân tích.
        self.demo = True
        self.demo_onset_min = 5  # phút dữ liệu để sự cố tăng dần đạt độ lớn đầy đủ
        self.start_delay_s = 3.0  # giây thực từ lúc chèn đến lúc sự cố bắt đầu
        self.auto_every_s = 30  # giây thực giữa hai lần chèn tự động
        self.playing = True
        self.mode = "auto"

        self.pos = min(START_POS, self.n - 2)
        self._acc = 0.0
        self.next_auto = 0
        self.reset_auto_timer()

        self.alarms: list[dict] = []
        self.first_alarm: dict[str, int] = {}
        self.model_state_hist = np.zeros(self.n, dtype=np.int8)
        self._limit_state = {k: 0 for k in KEYS}
        self._mstate, self._above_y, self._above_r, self._below = 0, 0, 0, 0
        self._alarm_counter = 0

        self._rebuild()
        self._replay_history()

    # ------------------------------------------------------------ dữ liệu
    def _rebuild(self):
        """Tính lại tín hiệu, điểm bất thường và quy cho kênh sau mỗi lần đổi sự cố hoặc mô hình."""
        self.X, self.labels, self.events = inject(self.X_clean, self.requests, self.ref, seed=self.seed + 1)
        self.scores = self.bundle.score_all(self.X)  # CHỈ truyền X, không truyền nhãn
        self.attr = self.bundle.channel_attribution(self.model, self.X)

    def norm_scores(self, name: str | None = None) -> np.ndarray:
        name = name or self.model
        return self.bundle.normalize(name, self.scores[name])

    def _replay_history(self):
        """Điền trạng thái cảnh báo cho phần lịch sử trước pos (không sinh báo động)."""
        s = np.nan_to_num(self.norm_scores(), nan=0.0)
        above, below, st = 0, 0, 0
        self._above_r = 0
        for i in range(self.pos + 1):
            st, above, below = self._model_transition(s[i], st, above, below)
            self.model_state_hist[i] = st
        self._mstate, self._above_y, self._below = st, above, below

    # ----------------------------------------------------------- sự cố
    def busy_until(self, preempt: bool = False) -> int | None:
        """Mẫu đầu tiên mà sự cố mới có thể bắt đầu mà không chồng lấn sự cố nào (None nếu chưa có).

        preempt=True: bỏ qua các sự cố CHƯA BẮT ĐẦU (chúng có thể bị hủy để nhường chỗ), chỉ tính
        các sự cố đang diễn ra hoặc đã xảy ra."""
        blockers = [e for e in self.events if e["start"] <= self.pos or not preempt]
        return max(e["end"] for e in blockers) + WINDOW if blockers else None

    def lead_samples(self, delay_s: float | None = None) -> int:
        """Số mẫu từ bây giờ đến lúc sự cố mới bắt đầu.

        Chế độ trình diễn: tính theo giây THỰC (mặc định start_delay_s), nên ở tốc độ 60× thì 3 giây thực
        là 18 mẫu. Tắt chế độ trình diễn: 1 phút dữ liệu như thiết kế gốc."""
        if not self.demo:
            return SAMPLES_PER_MIN
        d = self.start_delay_s if delay_s is None else delay_s
        return max(1, int(round(d * self.speed / SAMPLE_SECONDS)))

    def reset_auto_timer(self):
        """Đặt lại thời điểm chèn tự động kế tiếp: khoảng 5 giây thực nữa (trình diễn) hoặc theo chu kỳ phút dữ liệu."""
        if self.demo:
            self.next_auto = self.pos + self.lead_samples(5.0)
        else:
            self.next_auto = self.pos + self.auto_interval_min * SAMPLES_PER_MIN

    def _auto_gap(self) -> int:
        """Khoảng cách (mẫu) đến lần chèn tự động kế tiếp, có dao động ngẫu nhiên 60-140 %."""
        jitter = float(self.rng.uniform(0.6, 1.4))
        if self.demo:
            return max(1, int(self.auto_every_s * self.speed / SAMPLE_SECONDS * jitter))
        return int(self.auto_interval_min * SAMPLES_PER_MIN * jitter)

    def earliest_free(self, preempt: bool = False, lead: int | None = None) -> int:
        """Thời điểm sớm nhất (mẫu) có thể chèn sự cố mới: sau lead mẫu và sau các sự cố chặn chỗ."""
        e = self.pos + (self.lead_samples() if lead is None else lead)
        b = self.busy_until(preempt)
        return max(e, b) if b is not None else e

    def is_idle(self) -> bool:
        """True nếu không còn sự cố nào đang diễn ra hoặc đang chờ (kể cả đuôi một cửa sổ sau khi kết thúc)."""
        return all(e["end"] + WINDOW <= self.pos for e in self.events)

    def add_fault(self, req: FaultRequest, preempt: bool = False) -> dict:
        """Chèn sự cố vào tương lai của phiên.

        Mỗi lúc chỉ một sự cố, để nhãn thật và độ trễ phát hiện luôn rõ ràng. Với preempt=True (hành động
        chủ động của người dùng), các sự cố CHƯA BẮT ĐẦU chồng lấn sẽ bị hủy để nhường chỗ; sự cố đang
        diễn ra thì không hủy được. Số sự cố đã hủy lưu ở last_preempted."""
        errs = validate_request(req, self.n)
        if errs:
            raise ValueError("\n".join(errs))
        if req.start <= self.pos:
            raise ValueError("Sự cố phải bắt đầu ở tương lai (sau thời điểm hiện tại của phiên).")
        cancel = []
        for ev in self.events:
            if req.start < ev["end"] + WINDOW and ev["start"] < req.end + WINDOW:
                if preempt and ev["start"] > self.pos:
                    cancel.append(ev["id"])
                    continue
                if ev["mode"] == "auto":  # không để lộ thông tin sự cố tự động đang được giấu
                    raise ValueError(
                        "Đang có một sự cố khác diễn ra hoặc đã được lên lịch ở thời điểm này. "
                        "Hãy chọn thời điểm muộn hơn."
                    )
                raise ValueError(
                    f"Thời gian này chồng lấn sự cố {ev['id']} "
                    f"({fmt_time(ev['start'])} đến {fmt_time(ev['end'])}). "
                    f"Mỗi lúc chỉ nên có một sự cố; hãy bắt đầu sau {fmt_time(ev['end'] + WINDOW)}."
                )
        if cancel:
            self.requests = [r for r in self.requests if r.note.get("id") not in cancel]
        self.last_preempted = len(cancel)
        if self.demo and req.onset is None:  # trình diễn: sự cố tăng dần đạt độ lớn đầy đủ nhanh
            req.onset = max(1, int(self.demo_onset_min * SAMPLES_PER_MIN))
        self.counter += 1
        req.note["id"] = f"SC-{self.counter:03d}"
        self.requests.append(req)
        self._rebuild()
        return next(e for e in self.events if e["id"] == req.note["id"])

    def inject_random(self, fault_id: str | None = None, mode: str = "auto", preempt: bool = False):
        """Chèn một sự cố ngẫu nhiên (hoặc loại chỉ định), bắt đầu trong vòng 10 phút dữ liệu tới."""
        lead = self.lead_samples()
        req = make_request(
            self.rng,
            self.n,
            self.earliest_free(preempt, lead),
            fault_id=fault_id,
            mode=mode,
            max_start_delay=lead if self.demo else 10 * SAMPLES_PER_MIN,
            max_duration=self.auto_max_minutes * SAMPLES_PER_MIN,
        )
        if req is None:
            raise ValueError("Phiên không còn đủ thời gian để chèn sự cố loại này. Hãy bấm Phiên mới.")
        return self.add_fault(req, preempt=preempt)

    # --------------------------------------------------------- cảnh báo
    def _model_transition(self, s_norm, state, above, below):
        """Máy trạng thái cảnh báo mô hình với chống nhiễu (CONFIRM) và giữ trạng thái (CLEAR)."""
        if s_norm > self.yellow_norm:
            above += 1
            below = 0
        else:
            below += 1
            above = 0
        if s_norm > self.red_norm:
            self._above_r += 1
        else:
            self._above_r = 0
        if self._above_r >= CONFIRM:
            state = 2
        elif above >= CONFIRM and state < 1:
            state = 1
        elif state > 0 and below >= CLEAR:
            state = 0
        return state, above, below

    def _push_alarm(self, i, tag, level, source, message):
        self._alarm_counter += 1
        self.alarms.insert(
            0,
            {
                "id": self._alarm_counter,
                "i": i,
                "time": fmt_time(i),
                "tag": tag,
                "level": level,
                "source": source,
                "message": message,
                "acked": False,
            },
        )
        del self.alarms[200:]

    def _process(self, i: int):
        """Xử lý một mẫu mới: báo động theo giá trị và theo mô hình."""
        for c, key in enumerate(KEYS):
            v, (w, a) = self.X[i, c], self.limits[key]
            st = 2 if v >= a else 1 if v >= w else 0
            if st > self._limit_state[key]:
                ch = CH[key]
                lim = a if st == 2 else w
                self._push_alarm(
                    i,
                    ch.tag,
                    "red" if st == 2 else "yellow",
                    "Giá trị",
                    f"{ch.name} {v:.{ch.decimals}f} {ch.unit} vượt ngưỡng {'đỏ' if st == 2 else 'vàng'} {lim:g}",
                )
            self._limit_state[key] = st

        s = self.norm_scores()[i]
        s = 0.0 if np.isnan(s) else float(s)
        prev = self._mstate
        self._mstate, self._above_y, self._below = self._model_transition(s, self._mstate, self._above_y, self._below)
        self.model_state_hist[i] = self._mstate
        if self._mstate > prev:
            suspect = ""
            if self.attr is not None and not np.isnan(self.attr[i]).any():
                suspect = f"; kênh nghi ngờ {CH[KEYS[int(np.argmax(self.attr[i]))]].tag}"
            self._push_alarm(
                i,
                MODEL_SHORT[self.model],
                "red" if self._mstate == 2 else "yellow",
                "Mô hình",
                f"Bất thường: điểm {s:.1f}× ngưỡng{suspect}",
            )
        if self._mstate >= 1:  # ghi nhận lần cảnh báo đầu tiên của các sự cố đang diễn ra
            for ev in self.events:
                if ev["is_fault"] and ev["id"] not in self.first_alarm and ev["start"] <= i < ev["end"] + WINDOW - 1:
                    self.first_alarm[ev["id"]] = i

    # --------------------------------------------------------- phát lại
    def advance(self, real_seconds: float):
        """Chạy phiên thêm real_seconds giây thực (nhân tốc độ phát lại)."""
        if self.pos >= self.n - 1:
            self.playing = False  # hết dữ liệu phiên
            return
        if not self.playing:
            return
        self._acc += real_seconds * self.speed / SAMPLE_SECONDS
        steps = int(self._acc)
        self._acc -= steps
        for _ in range(steps):
            if self.pos >= self.n - 1:
                self.playing = False
                break
            self.pos += 1
            self._process(self.pos)
            if self.auto_on and self.mode == "auto" and self.pos >= self.next_auto:
                if not self.is_idle():  # còn sự cố đang chạy hoặc đang chờ: không xếp hàng thêm
                    self.next_auto = self.pos + (self.lead_samples(2.0) if self.demo else SAMPLES_PER_MIN)
                else:
                    try:
                        self.inject_random(mode="auto")
                        self.next_auto = self.pos + self._auto_gap()
                    except ValueError:  # chưa đủ chỗ trống: thử lại sau 10 phút dữ liệu
                        self.next_auto = self.pos + 10 * SAMPLES_PER_MIN

    def set_model(self, name: str):
        if name == self.model:
            return
        self.model = name
        self._mstate, self._above_y, self._above_r, self._below = 0, 0, 0, 0
        self.attr = self.bundle.channel_attribution(name, self.X)
        self.model_state_hist[:] = 0
        self._replay_history()

    def ack_all(self):
        for a in self.alarms:
            a["acked"] = True

    # ------------------------------------------------------------ truy vấn
    @property
    def finished(self) -> bool:
        return self.pos >= self.n - 1

    def current(self) -> dict:
        i = self.pos
        vals = {k: float(self.X[i, c]) for c, k in enumerate(KEYS)}
        states = {}
        for k, v in vals.items():
            w, a = self.limits[k]
            states[k] = 2 if v >= a else 1 if v >= w else 0
        s = self.norm_scores()[i]
        return {
            "i": i,
            "time": fmt_time(i),
            "values": vals,
            "states": states,
            "model_state": int(self._mstate),
            "score_norm": 0.0 if np.isnan(s) else float(s),
        }

    def suspect_channel(self) -> str | None:
        if self.attr is None or np.isnan(self.attr[self.pos]).any():
            return None
        return KEYS[int(np.argmax(self.attr[self.pos]))]

    def active_fault_count(self) -> int:
        return sum(1 for e in self.events if e["is_fault"] and e["start"] <= self.pos < e["end"])

    def log_rows(self, reveal: bool) -> list[dict]:
        """Nhật ký sự cố. Ở chế độ tự động, loại sự cố bị ẩn nếu chưa hiện đáp án."""
        rows = []
        for e in self.events:
            if e["start"] > self.pos and e["mode"] == "auto":
                continue  # sự cố tự động chưa xảy ra: chưa lộ
            hidden = e["mode"] == "auto" and not reveal
            fa = self.first_alarm.get(e["id"])
            rows.append(
                {
                    "id": e["id"],
                    "mode": e["mode"],
                    "name": "ẩn" if hidden else e["name"],
                    "channel": "ẩn" if hidden else e["channel"],
                    "start": fmt_time(e["start"]),
                    "end": fmt_time(e["end"]),
                    "first_alarm": fmt_time(fa) if fa is not None else "—",
                    "latency_min": None if fa is None else max(0, fa - e["start"]) * SAMPLE_SECONDS / 60,
                    "is_fault": e["is_fault"] if not hidden else None,
                    "status": "đang diễn ra"
                    if e["start"] <= self.pos < e["end"]
                    else "đã kết thúc"
                    if e["end"] <= self.pos
                    else "sắp tới",
                }
            )
        return rows

    def evaluate_so_far(self) -> dict:
        """Chấm điểm sau sự việc: mỗi mô hình phát hiện được bao nhiêu sự kiện trong phần đã chạy."""
        out = {}
        done = [e for e in self.events if e["end"] <= self.pos]
        end_idx = np.arange(WINDOW - 1, self.pos + 1)
        for name in self.scores:
            s = self.norm_scores(name)[end_idx]
            pred = (s > self.yellow_norm).astype(int)
            res = event_results(done, end_idx, pred, WINDOW)
            real = [r for r in res if r["is_fault"]]
            lat = [r["latency_min"] for r in real if r["detected"]]
            out[name] = {
                "detected": sum(r["detected"] for r in real),
                "total": len(real),
                "false_alarms_on_normal": sum(r["detected"] for r in res if not r["is_fault"]),
                "median_latency_min": float(np.median(lat)) if lat else None,
            }
        return out
