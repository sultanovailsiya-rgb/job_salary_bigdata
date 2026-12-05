"""Синтетическое расширение исходного датасета вакансий до объёма больших данных.

Исходный датасет с Kaggle содержит 250 000 записей — этого мало, чтобы говорить
о больших данных и обосновывать распределённую обработку. Поэтому я расширяю
датасет методом бутстрапа по строкам: случайно выбираю строки исходного набора
и добавляю небольшой шум к числовым признакам и целевой переменной.

Шум мал относительно стандартного отклонения, поэтому распределения признаков
и их связь с зарплатой сохраняются, а строки перестают быть точными копиями.
Все генераторы случайности работают от общего seed, поэтому датасет
воспроизводим: одинаковый seed и одинаковый исходный файл дают одинаковый
результат.
"""

import numpy as np
import pandas as pd

from src.config import (
    BIG_DATA_CSV,
    GEN_CHUNK_ROWS,
    NUMERIC_COLS,
    NUMERIC_NOISE_FRAC,
    RAW_CSV,
    SALARY_NOISE_FRAC,
    SEED,
    TARGET_COL,
    TARGET_ROWS,
)


def load_raw(path=None) -> pd.DataFrame:
    """Загружаю исходный датасет и проверяю, что все ожидаемые колонки на месте.

    Если путь не передан, беру его из конфигурации — так тесты могут
    подставить свой маленький файл.
    """
    path = RAW_CSV if path is None else path
    df = pd.read_csv(path)
    expected = set(NUMERIC_COLS + [TARGET_COL])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"В исходном датасете нет колонок: {sorted(missing)}")
    return df


def make_chunk(base: pd.DataFrame, rng: np.random.Generator, n_rows: int) -> pd.DataFrame:
    """Собираю чанк из случайных строк base с возмущением числовых признаков.

    Категориальные признаки копируются как есть (их значения дискретны),
    числовые и зарплата получают гауссов шум, после чего числовые признаки
    округляются и приводятся к диапазону исходного датасета.
    """
    idx = rng.integers(0, len(base), size=n_rows)
    chunk = base.iloc[idx].reset_index(drop=True)

    for col in NUMERIC_COLS + [TARGET_COL]:
        std = float(base[col].std())
        noise = rng.normal(
            0.0, std * NUMERIC_NOISE_FRAC if col != TARGET_COL else std * SALARY_NOISE_FRAC, n_rows
        )
        chunk[col] = chunk[col].astype("float64") + noise

    for col in NUMERIC_COLS:
        lo, hi = int(base[col].min()), int(base[col].max())
        chunk[col] = chunk[col].round().clip(lo, hi).astype("int64")

    chunk[TARGET_COL] = chunk[TARGET_COL].round(2)
    return chunk


def generate_big_csv(
    target_rows: int = TARGET_ROWS,
    out_path=BIG_DATA_CSV,
    chunk_rows: int = GEN_CHUNK_ROWS,
    seed: int = SEED,
    raw_path=None,
) -> dict:
    """Генерирую расширенный датасет и пишу его в CSV по чанкам.

    Возвращаю словарь с фактами о генерации: сколько строк записано,
    сколько чанков, seed и размер файла в байтах.
    """
    base = load_raw(raw_path)
    rng = np.random.default_rng(seed)

    written = 0
    chunks = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    while written < target_rows:
        n = min(chunk_rows, target_rows - written)
        chunk = make_chunk(base, rng, n)
        chunk.to_csv(out_path, mode="w" if written == 0 else "a", header=written == 0, index=False)
        written += n
        chunks += 1

    stats = {
        "rows": written,
        "chunks": chunks,
        "seed": seed,
        "file_bytes": out_path.stat().st_size,
        "base_rows": len(base),
    }
    return stats


def raw_stats(path=None) -> dict:
    """Считаю базовую статистику исходного датасета для отчёта."""
    df = load_raw(path)
    return {
        "rows": len(df),
        "cols": list(df.columns),
        "salary_min": float(df[TARGET_COL].min()),
        "salary_max": float(df[TARGET_COL].max()),
        "salary_mean": float(df[TARGET_COL].mean()),
        "salary_std": float(df[TARGET_COL].std()),
        "corr_experience": float(df[NUMERIC_COLS[0]].corr(df[TARGET_COL])),
    }


if __name__ == "__main__":
    info = generate_big_csv()
    print("Генерация завершена:")
    for key, value in info.items():
        print(f"  {key}: {value}")
