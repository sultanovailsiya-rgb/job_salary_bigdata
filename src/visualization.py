"""Визуализации для отчёта: графики сохраняются файлами в results/plots.

Все графики строятся по сохранённым результатам вычислений (metrics.json,
feature_importance.json, resources.json), поэтому их можно перерисовать
без повторного обучения.
"""

import json
from pathlib import Path

import matplotlib

from src.config import PLOTS_DIR, RESULTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def _load(name: str):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def plot_salary_distribution(df: pd.DataFrame, path=None) -> Path:
    """Распределение зарплат в исходных данных."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["salary"], bins=60, color="#4C72B0", edgecolor="white")
    ax.set_title("Распределение годовой зарплаты")
    ax.set_xlabel("Зарплата, $")
    ax.set_ylabel("Число вакансий")
    fig.tight_layout()
    path = Path(path) if path else PLOTS_DIR / "salary_distribution.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_salary_vs_experience(df: pd.DataFrame, path=None) -> Path:
    """Зависимость зарплаты от опыта работы."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sample = df.sample(min(5000, len(df)), random_state=42)
    ax.scatter(sample["experience_years"], sample["salary"], s=8, alpha=0.35, color="#55A868")
    means = df.groupby("experience_years")["salary"].mean()
    ax.plot(means.index, means.values, color="#C44E52", linewidth=2, label="средняя зарплата")
    ax.set_title("Зарплата против опыта работы")
    ax.set_xlabel("Опыт, лет")
    ax.set_ylabel("Зарплата, $")
    ax.legend()
    fig.tight_layout()
    path = Path(path) if path else PLOTS_DIR / "salary_vs_experience.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_models_comparison(path=None) -> Path:
    """Сравнение моделей по RMSE и R2 из metrics.json."""
    metrics = _load("metrics.json")["models"]

    names, rmse, r2 = [], [], []
    for name, m in metrics.items():
        names.append(name)
        rmse.append(m["RMSE (среднеквадратичная ошибка)"])
        r2.append(m["R2 (коэффициент детерминации)"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(names, rmse, color="#8172B2")
    axes[0].set_title("RMSE (меньше — лучше)")
    axes[0].set_xlabel("$")
    axes[1].barh(names, r2, color="#CCB974")
    axes[1].set_title("R2 (больше — лучше)")
    axes[1].set_xlabel("R2")
    fig.tight_layout()
    path = Path(path) if path else PLOTS_DIR / "models_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_importance(path=None) -> Path:
    """Агрегированная важность признаков из feature_importance.json."""
    data = _load("feature_importance.json")
    items = sorted(data.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, values, color="#4C72B0")
    ax.set_title("Важность признаков (градиентный бустинг)")
    ax.set_xlabel("Доля вклада")
    fig.tight_layout()
    path = Path(path) if path else PLOTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_resources(path=None, samples=None) -> Path:
    """Использование CPU и памяти во время прогона пайплайна."""
    if samples is None:
        samples = _load("resources.json")
    df = pd.DataFrame(samples)
    if df.empty:
        raise ValueError("Нет замеров ресурсов — сначала запустите пайплайн с мониторингом")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(df["t"], df["cpu_percent"], color="#C44E52")
    axes[0].set_title("Загрузка CPU во время прогона")
    axes[0].set_ylabel("%")
    axes[1].plot(df["t"], df["mem_mb"], color="#55A868")
    axes[1].set_title("Потребление памяти процессом")
    axes[1].set_ylabel("МБ")
    axes[1].set_xlabel("Время, с")
    fig.tight_layout()
    path = Path(path) if path else PLOTS_DIR / "resources.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_predictions(predictions_df: pd.DataFrame, path=None) -> Path:
    """Фактическая зарплата против предсказанной."""
    fig, ax = plt.subplots(figsize=(7, 7))
    sample = predictions_df.sample(min(10000, len(predictions_df)), random_state=42)
    ax.scatter(sample["salary"], sample["prediction"], s=6, alpha=0.3, color="#4C72B0")
    lo = min(sample["salary"].min(), sample["prediction"].min())
    hi = max(sample["salary"].max(), sample["prediction"].max())
    ax.plot([lo, hi], [lo, hi], color="#C44E52", linewidth=2)
    ax.set_title("Факт против прогноза")
    ax.set_xlabel("Фактическая зарплата, $")
    ax.set_ylabel("Предсказанная зарплата, $")
    fig.tight_layout()
    path = Path(path) if path else PLOTS_DIR / "actual_vs_predicted.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
