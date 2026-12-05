"""Тесты подготовки признаков и расчёта метрик."""

import pytest

from src.config import CATEGORICAL_COLS

TWO_ROWS_CSV = """job_title,experience_years,education_level,skills_count,industry,company_size,location,remote_work,certifications,salary
Dev,5,Master,10,IT,M,US,Yes,2,100000.0
Analyst,2,Bachelor,4,Media,S,DE,No,0,60000.0
"""  # noqa: E501


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    from src.etl_spark import _hadoop_native_options

    session = (
        SparkSession.builder.appName("tests-features")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.driver.extraJavaOptions", _hadoop_native_options())
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def two_rows(spark, tmp_path_factory):
    """Датасет из двух строк: создаю через CSV, чтобы не использовать Python worker."""
    from src.etl_spark import read_raw

    path = tmp_path_factory.mktemp("feat") / "two.csv"
    path.write_text(TWO_ROWS_CSV, encoding="utf-8")
    return read_raw(spark, path)


def test_add_domain_features_columns(two_rows):
    from src.features import add_domain_features

    out = add_domain_features(two_rows)
    for col in ["experience_sq", "experience_x_masters", "skills_total", "is_remote"]:
        assert col in out.columns
    row = out.filter("job_title = 'Dev'").first()
    assert row["experience_sq"] == 25
    assert row["experience_x_masters"] == 5
    assert row["skills_total"] == 12
    assert row["is_remote"] == 1.0


def test_feature_pipeline_has_all_categorical_inputs():
    from src.features import build_feature_pipeline

    pipeline = build_feature_pipeline()
    stage_types = [type(s).__name__ for s in pipeline.getStages()]
    assert stage_types.count("StringIndexer") == len(CATEGORICAL_COLS)
    assert stage_types.count("OneHotEncoder") == len(CATEGORICAL_COLS)
    assert stage_types[-1] == "VectorAssembler"


def test_pipeline_output_features_column(two_rows):
    from src.features import prepare_dataset

    out = prepare_dataset(two_rows)
    assert "features" in out.columns
    assert out.select("features").count() == 2
