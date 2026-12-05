"""Тесты мониторинга: дрейф модели и сбор ресурсов."""

import pytest

from src.monitoring import ResourceMonitor, check_model_drift


def test_drift_not_detected_when_stable():
    result = check_model_drift(current_mape=3.2, baseline_mape=3.0)
    assert result["status"] == "модель стабильна"
    assert result["drift_ratio"] == pytest.approx(1.067, abs=0.001)


def test_drift_detected_when_error_grows():
    result = check_model_drift(current_mape=4.0, baseline_mape=3.0)
    assert result["status"] == "требуется переобучение"
    assert result["drift_ratio"] > 1.2


def test_drift_threshold_is_configurable():
    result = check_model_drift(current_mape=3.3, baseline_mape=3.0, threshold=0.05)
    assert result["status"] == "требуется переобучение"


def test_baseline_must_be_positive():
    with pytest.raises(ValueError):
        check_model_drift(current_mape=3.0, baseline_mape=0)


def test_resource_monitor_collects_samples(tmp_path):
    import time

    monitor = ResourceMonitor(interval=0.1).start()
    time.sleep(0.5)
    samples = monitor.stop()
    assert len(samples) >= 2
    assert {"t", "cpu_percent", "mem_mb"} <= set(samples[0].keys())
    path = monitor.save(tmp_path / "res.json")
    assert path.exists()
