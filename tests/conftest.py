import pytest

from core.config import SAMPLES_PER_DAY, TRAIN_FRAC, VAL_FRAC
from core.simulator import simulate_normal
from core.training import fit_bundle


@pytest.fixture(scope="session")
def fast_bundle():
    """Bundle huấn luyện nhanh (ít epoch) trên 4 ngày dữ liệu, dùng chung cho mọi test."""
    n = 4 * SAMPLES_PER_DAY
    X = simulate_normal(n, seed=11)
    te, ve = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    bundle, _ = fit_bundle(X[:te], X[te:ve], seed=11, fast=True)
    return bundle


@pytest.fixture()
def clean():
    X = simulate_normal(3 * SAMPLES_PER_DAY, seed=5)
    from core.simulator import channel_reference

    return X, channel_reference(X)
