"""Тесты генератора данных: воспроизводимость и корректность структуры."""

import numpy as np
import pandas as pd

from src.config import NUMERIC_COLS, TARGET_COL
from src.data_gen import generate_big_csv, load_raw, make_chunk


def test_load_raw_columns():
    df = load_raw()
    assert len(df) > 0
    for col in NUMERIC_COLS + [TARGET_COL]:
        assert col in df.columns


def test_make_chunk_preserves_columns():
    base = load_raw()
    rng = np.random.default_rng(0)
    chunk = make_chunk(base, rng, 1000)
    assert len(chunk) == 1000
    assert list(chunk.columns) == list(base.columns)


def test_generation_is_reproducible(tmp_path):
    out1 = tmp_path / "a.csv"
    out2 = tmp_path / "b.csv"
    generate_big_csv(target_rows=5000, out_path=out1, chunk_rows=2500, seed=7)
    generate_big_csv(target_rows=5000, out_path=out2, chunk_rows=2500, seed=7)
    df1 = pd.read_csv(out1)
    df2 = pd.read_csv(out2)
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seed_gives_different_rows(tmp_path):
    out1 = tmp_path / "a.csv"
    out2 = tmp_path / "b.csv"
    generate_big_csv(target_rows=5000, out_path=out1, chunk_rows=2500, seed=7)
    generate_big_csv(target_rows=5000, out_path=out2, chunk_rows=2500, seed=8)
    df1 = pd.read_csv(out1)
    df2 = pd.read_csv(out2)
    assert not df1["salary"].equals(df2["salary"])


def test_generated_salary_in_reasonable_range(tmp_path):
    out = tmp_path / "a.csv"
    generate_big_csv(target_rows=5000, out_path=out, chunk_rows=5000, seed=42)
    df = pd.read_csv(out)
    base = load_raw()
    # шум мал, поэтому выпадения за пределы исходного диапазона допустимы,
    # но не должны быть радикальными: оставляю запас 20%
    lo = base[TARGET_COL].min() * 0.8
    hi = base[TARGET_COL].max() * 1.2
    assert df[TARGET_COL].between(lo, hi).all()


def test_chunk_counts_add_up(tmp_path):
    out = tmp_path / "a.csv"
    stats = generate_big_csv(target_rows=7000, out_path=out, chunk_rows=3000, seed=42)
    assert stats["rows"] == 7000
    assert stats["chunks"] == 3  # 3000 + 3000 + 1000
    df = pd.read_csv(out)
    assert len(df) == 7000
