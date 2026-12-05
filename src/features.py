"""Feature engineering: новые признаки и пайплайн подготовки признаков.

Замечание по прошлой работе было «добавить Feature Engineering» — здесь я
добавляю признаки, которые описывают нелинейные зависимости, а всё преобразование
собираю в единый Pipeline: его шаги выполняются по порядку автоматически,
без ручных действий между этапами.
"""

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler

from src.config import CATEGORICAL_COLS, NUMERIC_COLS


def add_domain_features(df):
    """Добавляю признаки поверх сырых данных.

    - experience_sq: квадрат опыта — зарплата растёт с опытом нелинейно;
    - experience_x_masters: опыт с поправкой на магистратуру/докторантуру;
    - skills_total: суммарный «капитал навыков» (навыки + сертификаты);
    - is_remote: удалённая работа кодируется числом.
    """
    from pyspark.sql import functions as F

    df = df.withColumn("experience_sq", F.col("experience_years") * F.col("experience_years"))
    df = df.withColumn(
        "experience_x_masters",
        F.col("experience_years")
        * F.when(F.col("education_level").isin("Master", "PhD"), 1.0).otherwise(0.0),
    )
    df = df.withColumn("skills_total", F.col("skills_count") + F.col("certifications"))
    df = df.withColumn("is_remote", F.when(F.col("remote_work") == "Yes", 1.0).otherwise(0.0))
    return df


def build_feature_pipeline(input_cols=None) -> Pipeline:
    """Собираю пайплайн признаков: индексация категорий, one-hot, сборка вектора.

    Категориальные колонки проходят через StringIndexer и OneHotEncoder,
    числовые и мои новые признаки добавляются как есть. В конце VectorAssembler
    собирает всё в одну колонку features, с которой работают модели Spark MLlib.
    """
    if input_cols is None:
        input_cols = NUMERIC_COLS + [
            "experience_sq",
            "experience_x_masters",
            "skills_total",
            "is_remote",
        ]

    stages = []
    encoded_cols = []
    for col in CATEGORICAL_COLS:
        indexer = StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        encoder = OneHotEncoder(inputCols=[f"{col}_idx"], outputCols=[f"{col}_oh"])
        stages.extend([indexer, encoder])
        encoded_cols.append(f"{col}_oh")

    assembler = VectorAssembler(
        inputCols=input_cols + encoded_cols,
        outputCol="features",
        handleInvalid="keep",
    )
    stages.append(assembler)
    return Pipeline(stages=stages)


def prepare_dataset(df):
    """Применяю признаки и пайплайн к данным, возвращаю готовый датасет."""
    df = add_domain_features(df)
    pipeline = build_feature_pipeline()
    model = pipeline.fit(df)
    return model.transform(df)
