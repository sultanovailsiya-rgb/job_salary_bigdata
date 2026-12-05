"""Мониторинг: дрейф модели и использование ресурсов во время вычислений.

check_model_drift сравнивает текущую ошибку модели с базовой: если MAPE вырос
больше чем на 20%, модель считается дрейфующей и её нужно переобучать.

Ресурсы снимаются фоновым потоком во время прогона пайплайна, чтобы в отчёт
можно было положить графики использования CPU и памяти.
"""

import json
import threading
import time
from pathlib import Path

import psutil

from src.config import DRIFT_THRESHOLD, RESULTS_DIR


def check_model_drift(
    current_mape: float, baseline_mape: float, threshold: float = DRIFT_THRESHOLD
) -> dict:
    """Сравниваю текущий MAPE с базовым и решаю, нужен ли переобуч.

    current_mape и baseline_mape — в процентах. Сигнал срабатывает, когда
    ошибка выросла более чем на threshold (20% от базовой).
    """
    if baseline_mape <= 0:
        raise ValueError("Базовый MAPE должен быть положительным")

    ratio = current_mape / baseline_mape
    drifted = ratio > 1 + threshold
    return {
        "current_mape": round(current_mape, 3),
        "baseline_mape": round(baseline_mape, 3),
        "drift_ratio": round(ratio, 3),
        "threshold": threshold,
        "status": "требуется переобучение" if drifted else "модель стабильна",
    }


class ResourceMonitor:
    """Снимаю загрузку CPU и память каждые interval секунд в фоновом потоке."""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: list = []
        self._stop = threading.Event()
        self._thread = None
        self._process = psutil.Process()

    def _loop(self):
        while not self._stop.is_set():
            mem = self._process.memory_info().rss / (1024**2)
            self.samples.append(
                {
                    "t": round(time.time() - self._t0, 2),
                    "cpu_percent": psutil.cpu_percent(interval=None),
                    "mem_mb": round(mem, 1),
                }
            )
            self._stop.wait(self.interval)

    def start(self):
        self._t0 = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> list:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.samples

    def save(self, path=None) -> Path:
        path = Path(path) if path else RESULTS_DIR / "resources.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.samples, indent=2), encoding="utf-8")
        return path
