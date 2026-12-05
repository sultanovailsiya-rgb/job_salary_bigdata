"""Общие фикстуры тестов.

Исходный датасет Kaggle лежит в data/ и не хранится в git, поэтому на CI его
нет. Фикстура raw_csv создаёт маленький синтетический CSV с той же структурой
и подменяет путь к исходным данным — тесты становятся независимыми от файлов.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import SEED

JOB_TITLES = ["Data Analyst", "Data Scientist", "ML Engineer", "Product Manager", "Dev"]
EDUCATION = ["Bachelor", "Master", "PhD"]
INDUSTRIES = ["IT", "Media", "Healthcare", "Telecom"]
COMPANIES = ["S", "M", "L", "Startup"]
LOCATIONS = ["USA", "India", "Germany", "Canada", "Singapore"]
REMOTE = ["Yes", "No", "Hybrid"]

COLUMNS = [
    "job_title",
    "experience_years",
    "education_level",
    "skills_count",
    "industry",
    "company_size",
    "location",
    "remote_work",
    "certifications",
    "salary",
]


@pytest.fixture(scope="module")
def raw_csv(tmp_path_factory):
    """Маленький исходный датасет для тестов: та же структура, что и у Kaggle-файла."""
    rng = np.random.default_rng(SEED)
    n = 300
    df = pd.DataFrame(
        {
            "job_title": rng.choice(JOB_TITLES, n),
            "experience_years": rng.integers(0, 21, n),
            "education_level": rng.choice(EDUCATION, n),
            "skills_count": rng.integers(1, 30, n),
            "industry": rng.choice(INDUSTRIES, n),
            "company_size": rng.choice(COMPANIES, n),
            "location": rng.choice(LOCATIONS, n),
            "remote_work": rng.choice(REMOTE, n),
            "certifications": rng.integers(0, 6, n),
        }
    )
    # зарплата растёт с опытом — как в реальном датасете
    df["salary"] = (40_000 + df["experience_years"] * 5_000 + rng.normal(0, 8_000, n)).round(2)

    path = tmp_path_factory.mktemp("raw") / "raw_small.csv"
    df.to_csv(path, index=False)
    return path
