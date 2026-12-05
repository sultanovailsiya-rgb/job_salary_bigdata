"""Тесты ETL-пайплайна: схема, очистка, запись Parquet, DAG."""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.config import PARTITION_COLS, TARGET_COL
from src.etl_spark import clean, define_schema, etl_pipeline, read_raw, save_dag, write_parquet


@pytest.fixture(scope="module")
def spark():
    from src.etl_spark import _hadoop_native_options

    session = (
        SparkSession.builder.appName("tests")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.driver.extraJavaOptions", _hadoop_native_options())
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def small_csv(tmp_path_factory, raw_csv):
    from src.data_gen import generate_big_csv

    path = tmp_path_factory.mktemp("data") / "small.csv"
    generate_big_csv(target_rows=5000, out_path=path, chunk_rows=5000, seed=42, raw_path=raw_csv)
    return path


def test_schema_has_all_columns():
    schema = define_schema()
    names = [f.name for f in schema.fields]
    assert names == [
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


def test_read_raw_applies_schema(spark, small_csv):
    df = read_raw(spark, small_csv)
    assert df.schema["experience_years"].dataType.simpleString() == "int"
    assert df.schema["salary"].dataType.simpleString() == "double"
    assert df.count() == 5000


def test_clean_removes_invalid_rows(spark, small_csv, tmp_path):
    df = read_raw(spark, small_csv)
    bad_path = tmp_path / "bad.csv"
    bad_path.write_text(
        "job_title,experience_years,education_level,skills_count,industry,"
        "company_size,location,remote_work,certifications,salary\n"
        "X,1,Master,1,IT,S,US,No,0,-5.0\n",
        encoding="utf-8",
    )
    bad = read_raw(spark, bad_path)
    df2 = df.union(bad)
    cleaned = clean(df2)
    assert cleaned.filter(F.col(TARGET_COL) <= 0).count() == 0
    assert cleaned.count() <= df2.count()


def test_write_parquet_partitioned(spark, small_csv, tmp_path):
    df = clean(read_raw(spark, small_csv))
    out = tmp_path / "pq"
    write_parquet(df, out, partition_cols=PARTITION_COLS)
    files = list(out.rglob("*.parquet"))
    assert len(files) > 0
    partitions = [p.name for p in out.iterdir() if p.is_dir() and "=" in p.name]
    assert any(p.startswith(PARTITION_COLS[0]) for p in partitions)

    back = spark.read.parquet(str(out))
    assert back.count() == df.count()


def test_save_dag_writes_plan(spark, small_csv, tmp_path):
    df = clean(read_raw(spark, small_csv))
    path = save_dag(df, tmp_path / "dag.txt")
    text = path.read_text(encoding="utf-8")
    assert "Physical Plan" in text or "Parsed Logical Plan" in text


def test_etl_pipeline_report(spark, small_csv, tmp_path):
    report = etl_pipeline(spark, small_csv, tmp_path / "out", report_path=tmp_path / "rep.json")
    assert report["stages"]["read"]["rows"] > 0
    assert report["stages"]["write_parquet"]["format"] == "parquet"
    assert report["out_files"] > 0
    assert (tmp_path / "rep.json").exists()
