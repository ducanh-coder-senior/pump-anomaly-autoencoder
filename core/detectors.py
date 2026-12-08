"""Các bộ phát hiện bất thường (đều học CHỈ trên dữ liệu bình thường, không dùng nhãn).

Interface chung:
  fit(W)               W: (N, window, C) dữ liệu bình thường đã chuẩn hóa
  score(W) -> (N,)     càng lớn càng bất thường
  channel_scores(W)    (N, C) mức bất thường theo từng kênh (để chỉ ra kênh nghi ngờ), hoặc None
  calibrate(Wv, pct)   hiệu chuẩn trên validation bình thường (chỉ ảnh hưởng bộ lai)

Năm bộ phát hiện:
  zscore            truyền thống: quy tắc 3σ
  iforest           học máy cổ điển: Isolation Forest
  autoencoder       đề tài chính: Autoencoder Dense
  lstm_autoencoder  AI thứ hai: LSTM-Autoencoder
  autoencoder_rule  đề xuất cải tiến: Autoencoder + luật cảm biến kẹt
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn

from .config import RED_FACTOR, THRESHOLD_PCT


# =================================================================== truyền thống
class ZScoreDetector:
    """Quy tắc 3σ: điểm = độ lệch chuẩn hóa |z| lớn nhất trong cửa sổ.
    Dữ liệu đã được chuẩn hóa theo thống kê huấn luyện nên |z| chính là điểm."""

    name = "zscore"

    def fit(self, W):
        return self

    def score(self, W):
        return np.abs(W).max(axis=(1, 2))

    def channel_scores(self, W):
        return np.abs(W).max(axis=1)

    def calibrate(self, Wv, pct):
        pass


# =================================================================== học máy cổ điển
class IsolationForestDetector:
    """Isolation Forest trên cửa sổ đã làm phẳng."""

    name = "iforest"

    def __init__(self, seed=42, n_estimators=200, max_train=20000):
        self.seed, self.n_estimators, self.max_train = seed, n_estimators, max_train
        self.model = None

    def fit(self, W):
        flat = W.reshape(len(W), -1)
        if len(flat) > self.max_train:
            rng = np.random.default_rng(self.seed)
            flat = flat[rng.choice(len(flat), self.max_train, replace=False)]
        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=-1)
        self.model.fit(flat)
        return self

    def score(self, W):
        return -self.model.score_samples(W.reshape(len(W), -1))

    def channel_scores(self, W):
        return None

    def calibrate(self, Wv, pct):
        pass

    def save(self, path: Path):
        joblib.dump(self.model, path / "iforest.joblib")

    def load(self, path: Path):
        self.model = joblib.load(path / "iforest.joblib")
        return self


# =================================================================== mạng nơ-ron
class DenseAE(nn.Module):
    """Autoencoder kết nối đầy đủ: nén cửa sổ phẳng xuống không gian ẩn rồi tái tạo lại."""

    def __init__(self, window, n_features, hidden=64, latent=16):
        super().__init__()
        dim = window * n_features
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        b = x.shape[0]
        return self.net(x.reshape(b, -1)).reshape(x.shape)


class LSTMAE(nn.Module):
    """LSTM-Autoencoder: encoder LSTM nén chuỗi thành vector ẩn, decoder LSTM giải nén."""

    def __init__(self, window, n_features, hidden=32, latent=8):
        super().__init__()
        self.window = window
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        dec_in = self.from_latent(z).unsqueeze(1).repeat(1, self.window, 1)
        dec_out, _ = self.decoder(dec_in)
        return self.out(dec_out)


class AutoencoderDetector:
    """Bọc Autoencoder thành bộ phát hiện. Điểm = sai số tái tạo (MSE) của cửa sổ."""

    def __init__(self, arch: str, name: str, epochs: int, seed=42, lr=1e-3, batch_size=256):
        self.arch, self.name, self.epochs = arch, name, epochs
        self.seed, self.lr, self.batch_size = seed, lr, batch_size
        self.model = None
        self.shape = None
        self.loss_history: list[float] = []

    def _build(self, window, n_features):
        return DenseAE(window, n_features) if self.arch == "dense" else LSTMAE(window, n_features)

    def fit(self, W):
        torch.manual_seed(self.seed)
        self.shape = (W.shape[1], W.shape[2])
        self.model = self._build(*self.shape)
        data = torch.from_numpy(np.ascontiguousarray(W)).float()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.loss_history = []
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(data))
            total = 0.0
            for i in range(0, len(data), self.batch_size):
                xb = data[perm[i : i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(self.model(xb), xb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            self.loss_history.append(total / len(data))
        self.model.eval()
        return self

    def _errors(self, W, per_channel: bool, batch_size=4096):
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(W), batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(W[i : i + batch_size])).float()
                se = (self.model(xb) - xb) ** 2
                out.append((se.mean(dim=1) if per_channel else se.mean(dim=(1, 2))).numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def score(self, W):
        return self._errors(W, per_channel=False)

    def channel_scores(self, W):
        return self._errors(W, per_channel=True)

    def calibrate(self, Wv, pct):
        pass

    def save(self, path: Path):
        torch.save({"state": self.model.state_dict(), "shape": self.shape}, path / f"{self.name}.pt")

    def load(self, path: Path):
        ck = torch.load(path / f"{self.name}.pt", map_location="cpu")
        self.shape = tuple(ck["shape"])
        self.model = self._build(*self.shape)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        return self


# =================================================================== luật kẹt + bộ lai
class FrozenRule:
    """Luật cảm biến kẹt/đứng yên: nếu biên độ dao động của một kênh trong L mẫu cuối
    nhỏ hơn một phần nhỏ của nhiễu bình thường thì kênh đó bị coi là đứng yên.
    Điểm là 1 nếu có kênh đứng yên, ngược lại 0. Mô hình tái tạo bỏ sót loại lỗi này."""

    def __init__(self, length=18, eps_factor=0.02):
        self.length, self.eps_factor = length, eps_factor
        self.eps = None

    def fit(self, W):
        noise = np.diff(W, axis=1).std(axis=(0, 1)) / np.sqrt(2.0)  # nhiễu theo kênh (đơn vị chuẩn hóa)
        self.eps = self.eps_factor * noise
        return self

    def channel_flags(self, W):
        tail = W[:, -self.length :, :]
        return ((tail.max(axis=1) - tail.min(axis=1)) <= self.eps).astype(float)  # (N, C)

    def score(self, W):
        return self.channel_flags(W).max(axis=1)


class HybridDetector:
    """Autoencoder + luật kẹt. Điểm = max(sai số AE chuẩn hóa, luật * K).
    Chuẩn hóa AE theo phân vị trên validation bình thường nên ngưỡng tự nhiên ≈ 1."""

    name = "autoencoder_rule"
    RULE_SCORE = 3.0

    def __init__(self, ae: AutoencoderDetector, rule: FrozenRule | None = None):
        self.ae, self.rule = ae, rule or FrozenRule()
        self.scale = 1.0
        self.ch_scale = None

    def fit(self, W):
        self.rule.fit(W)  # AE đã được huấn luyện riêng, không huấn luyện lại
        return self

    def calibrate(self, Wv, pct):
        self.scale = float(np.percentile(self.ae.score(Wv), pct)) + 1e-12
        self.ch_scale = np.percentile(self.ae.channel_scores(Wv), pct, axis=0) + 1e-12

    def score(self, W):
        return np.maximum(self.ae.score(W) / self.scale, self.RULE_SCORE * self.rule.score(W))

    def channel_scores(self, W):
        ch = self.ae.channel_scores(W) / self.ch_scale
        return np.maximum(ch, self.RULE_SCORE * self.rule.channel_flags(W))


# =================================================================== bundle
class DetectorBundle:
    """Bộ chuẩn hóa + cả 5 bộ phát hiện + ngưỡng đã hiệu chuẩn. Có thể lưu/nạp từ đĩa."""

    def __init__(self, window, mean, std, detectors: dict, stats: dict, ch_ref: dict | None = None):
        self.window, self.mean, self.std = window, np.asarray(mean), np.asarray(std)
        self.detectors, self.stats = detectors, stats
        self.ch_ref = ch_ref or {}

    # ---- chấm điểm
    def scale(self, X):
        return (X - self.mean) / self.std

    def windows(self, X):
        from .preprocessing import make_windows

        return make_windows(self.scale(X), self.window)

    def score_all(self, X, names=None):
        """Điểm bất thường của từng mô hình, mảng dài len(X) (NaN cho window-1 mẫu đầu)."""
        W, _, end = self.windows(X)
        out = {}
        for name in names or self.detectors:
            s = np.full(len(X), np.nan)
            s[end] = self.detectors[name].score(W)
            out[name] = s
        return out

    def channel_attribution(self, name, X):
        """Mức bất thường theo kênh (đã chuẩn hóa), mảng (len(X), C) với NaN ở đầu."""
        det = self.detectors[name]
        W, _, end = self.windows(X)
        ch = det.channel_scores(W)
        if ch is None:
            return None
        ref = self.ch_ref.get(name)
        if ref is not None:
            ch = ch / ref
        out = np.full((len(X), ch.shape[1]), np.nan)
        out[end] = ch
        return out

    def normalize(self, name, score):
        """Điểm chuẩn hóa: 0 ≈ trung vị bình thường, 1 = ngưỡng vàng, RED_FACTOR = ngưỡng đỏ."""
        st = self.stats[name]
        return (score - st["med"]) / (st["thr"] - st["med"] + 1e-12)

    # ---- lưu / nạp
    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for det in self.detectors.values():
            if hasattr(det, "save"):
                det.save(path)
        meta = {
            "window": self.window,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "stats": self.stats,
            "ch_ref": {k: np.asarray(v).tolist() for k, v in self.ch_ref.items()},
            "rule_eps": self.detectors["autoencoder_rule"].rule.eps.tolist(),
            "hybrid_scale": self.detectors["autoencoder_rule"].scale,
            "hybrid_ch_scale": self.detectors["autoencoder_rule"].ch_scale.tolist(),
        }
        (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        ae = AutoencoderDetector("dense", "autoencoder", epochs=0).load(path)
        lstm = AutoencoderDetector("lstm", "lstm_autoencoder", epochs=0).load(path)
        iforest = IsolationForestDetector().load(path)
        hybrid = HybridDetector(ae)
        hybrid.rule.eps = np.array(meta["rule_eps"])
        hybrid.scale = meta["hybrid_scale"]
        hybrid.ch_scale = np.array(meta["hybrid_ch_scale"])
        dets = {
            "zscore": ZScoreDetector(),
            "iforest": iforest,
            "autoencoder": ae,
            "lstm_autoencoder": lstm,
            "autoencoder_rule": hybrid,
        }
        ch_ref = {k: np.array(v) for k, v in meta["ch_ref"].items()}
        return cls(meta["window"], meta["mean"], meta["std"], dets, meta["stats"], ch_ref)


def build_detectors(seed: int, fast: bool = False) -> dict:
    """Tạo 5 bộ phát hiện (chưa huấn luyện). fast=True dùng cho test."""
    ae = AutoencoderDetector("dense", "autoencoder", epochs=25 if fast else 40, seed=seed)
    lstm = AutoencoderDetector("lstm", "lstm_autoencoder", epochs=8 if fast else 20, seed=seed)
    return {
        "zscore": ZScoreDetector(),
        "iforest": IsolationForestDetector(seed=seed, n_estimators=40 if fast else 200),
        "autoencoder": ae,
        "lstm_autoencoder": lstm,
        "autoencoder_rule": HybridDetector(ae),
    }


def fit_and_calibrate(detectors: dict, W_train, W_val_normal, pct=THRESHOLD_PCT):
    """Huấn luyện từng bộ phát hiện rồi tính thống kê ngưỡng trên validation bình thường.

    Trả về (stats, ch_ref, fit_seconds):
      stats[name] = {"med", "thr", "red"}   trung vị, ngưỡng vàng (phân vị pct), ngưỡng đỏ
      ch_ref[name] = phân vị pct của điểm theo kênh trên validation (để chuẩn hóa chỉ ra kênh)
    """
    import time

    stats, ch_ref, fit_s = {}, {}, {}
    for name, det in detectors.items():
        t0 = time.perf_counter()
        if name != "autoencoder_rule":  # bộ lai dùng lại AE đã huấn luyện
            det.fit(W_train)
        else:
            det.fit(W_train)
            det.calibrate(W_val_normal, pct)
        fit_s[name] = round(time.perf_counter() - t0, 2)
        sv = det.score(W_val_normal)
        med, thr = float(np.median(sv)), float(np.percentile(sv, pct))
        stats[name] = {"med": med, "thr": thr, "red": med + RED_FACTOR * (thr - med)}
        ch = det.channel_scores(W_val_normal)
        if ch is not None:
            ch_ref[name] = np.percentile(ch, pct, axis=0) + 1e-12
    return stats, ch_ref, fit_s
