"""Конфигурация проекта: пути, seed, параметры данных и модели."""

from pathlib import Path

# Пути
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_CSV = DATA_DIR / "job_salary_prediction_dataset.csv"
BIG_DATA_DIR = DATA_DIR / "jobs_big"
BIG_DATA_CSV = DATA_DIR / "jobs_big.csv"

# Воспроизводимость: все случайные генераторы опираются на этот seed
SEED = 42

# Параметры синтетического расширения датасета
TARGET_ROWS = 70_000_000  # целевой объём расширенного датасета (~5 ГБ CSV)
GEN_CHUNK_ROWS = 1_000_000  # строк на один чанк при записи CSV
SALARY_NOISE_FRAC = 0.02  # доля std для шума целевой переменной
NUMERIC_NOISE_FRAC = 0.05  # доля std для шума числовых признаков

# Схема исходного датасета
CATEGORICAL_COLS = [
    "job_title",
    "education_level",
    "industry",
    "company_size",
    "location",
    "remote_work",
]
NUMERIC_COLS = ["experience_years", "skills_count", "certifications"]
TARGET_COL = "salary"
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

# Параметры партиционирования при записи Parquet
PARTITION_COLS = ["location", "education_level"]

# Параметры модели
TEST_SIZE = 0.2
CV_FOLDS = 3
N_ESTIMATORS = 100
LEARNING_RATE = 0.1
MAX_DEPTH = 6

# Порог дрейфа модели: сигнал, если MAPE вырос более чем на 20%
DRIFT_THRESHOLD = 0.2
