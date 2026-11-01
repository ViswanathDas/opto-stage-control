"""Regression tests for the README numbers (fixed seed, 50 Hz bandwidth)."""
import numpy as np
import pytest

from src.model.stage import StageParams, natural_frequency, damping_ratio
from src.analysis.error_budget import compute_error_budget

SOURCES = ["sensor_noise", "floor_vibration", "actuator_noise",
           "thermal_drift", "computational_delay"]


@pytest.fixture(scope="module")
def budget():
    return compute_error_budget(StageParams(), controller_bandwidth_hz=50.0, dt=1e-4)


def test_total_matches_readme(budget):
    assert budget["total_rss"] * 1e9 == pytest.approx(0.91, abs=0.02)


def test_total_is_rss_of_sources(budget):
    rss = np.sqrt(sum(budget[k] ** 2 for k in SOURCES))
    assert budget["total_rss"] == pytest.approx(rss, rel=1e-12)


def test_variance_shares_sum_to_one(budget):
    shares = [(budget[k] / budget["total_rss"]) ** 2 for k in SOURCES]
    assert sum(shares) == pytest.approx(1.0, rel=1e-9)


def test_sensor_noise_dominates(budget):
    share = (budget["sensor_noise"] / budget["total_rss"]) ** 2
    assert share == pytest.approx(0.869, abs=0.01)
    assert all(budget["sensor_noise"] > budget[k] for k in SOURCES if k != "sensor_noise")


def test_stage_parameters_match_readme():
    p = StageParams()
    assert natural_frequency(p) == pytest.approx(70.7, abs=0.1)
    assert damping_ratio(p) == pytest.approx(0.071, abs=0.001)
