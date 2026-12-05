"""ETL-пайплайн на PySpark: чтение, очистка, преобразование и сохранение данных.

Этот модуль закрывает требования к обработке больших данных:
- определение схемы (схема задаётся явно, а не угадывается из CSV);
- изменение типа файлов (CSV -> Parquet);
- сжатие данных (snappy по умолчанию у Parquet, дополнительно можно gzip);
- партиционирование по колонкам с низкой кардинальностью;
- кеширование промежуточного датасета, который используется несколько раз;
- представление DAG вычислений (план запроса Spark сохраняется в файл).

Код одинаково работает локально (local[*]) и в кластере Yandex DataSphere —
меняется только способ создания сессии.
"""

import json
import os
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.config import (
    FEATURE_COLS,
    NUMERIC_COLS,
    PARTITION_COLS,
    RESULTS_DIR,
    TARGET_COL,
)


def get_spark_session(
    app_name: str = "job-salary-bigdata", master: str = "local[*]"
) -> SparkSession:
    """Создаю Spark-сессию.

    Локально используется local[*] (все ядра машины), в DataSphere этот же код
    подключается к кластеру — достаточно передать другой master.
    """
    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.driver.extraJavaOptions", _hadoop_native_options())
        .config("spark.local.dir", _spark_local_dir())
        .getOrCreate()
    )


def _spark_local_dir() -> str:
    """Каталог для временных файлов Spark (spill при сортировке и shuffle).

    По умолчанию Spark использует системный временный каталог; если системный
    диск почти заполнен, запись spill'а падает с ошибкой памяти. Я указываю
    каталог рядом с проектом, его можно переопределить переменной SPARK_LOCAL_DIRS.
    """
    default = str(Path(__file__).resolve().parent.parent / "spark-tmp")
    return os.environ.get("SPARK_LOCAL_DIRS", default)


def _hadoop_native_options() -> str:
    """На Windows нужно указать JVM, где лежит нативная библиотека hadoop.dll.

    Без этого Hadoop не может проверять права на файлы и запись падает с
    UnsatisfiedLinkError. В Linux-окружении (DataSphere) переменная HADOOP_HOME
    обычно не нужна, опция просто вернёт пустую строку.
    """
    hadoop_home = os.environ.get("HADOOP_HOME")
    if hadoop_home and os.name == "nt":
        return f"-Djava.library.path={hadoop_home}/bin"
    return ""


def define_schema() -> StructType:
    """Явно описываю схему датасета.

    Я задаю типы вручную, чтобы Spark не тратил время на вывод схемы по данным
    и чтобы числовые колонки сразу имели нужные типы.
    """
    fields = [
        StructField("job_title", StringType(), True),
        StructField("experience_years", IntegerType(), True),
        StructField("education_level", StringType(), True),
        StructField("skills_count", IntegerType(), True),
        StructField("industry", StringType(), True),
        StructField("company_size", StringType(), True),
        StructField("location", StringType(), True),
        StructField("remote_work", StringType(), True),
        StructField("certifications", IntegerType(), True),
        StructField("salary", DoubleType(), True),
    ]
    return StructType(fields)


def read_raw(spark: SparkSession, path) -> DataFrame:
    """Читаю исходный CSV с явной схемой."""
    return (
        spark.read.option("header", True)
        .option("mode", "PERMISSIVE")
        .schema(define_schema())
        .csv(str(path))
    )


def clean(df):
    """Очищаю данные: пропуски, неположительные зарплаты, экстремальные выбросы.

    Выбросы в зарплате отсекаю по 99-му перцентилю — так же, как в исходном
    анализе маленького датасета.
    """
    df = df.dropna(subset=[TARGET_COL] + NUMERIC_COLS)

    # относительная ошибка 0.001: при 1% алгоритм оценки квантиля на наших
    # данных возвращал максимум вместо 99-го перцентиля и не удалял выбросы
    q99 = df.approxQuantile(TARGET_COL, [0.99], 0.001)[0]
    df = df.filter((F.col(TARGET_COL) > 0) & (F.col(TARGET_COL) <= q99))

    for col in NUMERIC_COLS:
        df = df.filter(F.col(col) >= 0)

    return df


def save_dag(df, path):
    """Сохраняю план запроса Spark (DAG вычислений) в текстовый файл.

    Spark выполняет преобразования лениво: пока нет действия, реальных
    вычислений не происходит. explain(extended=True) показывает, из каких шагов
    состоит физический план — это и есть представление DAG пайплайна.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(extended=True)
    path.write_text(buf.getvalue(), encoding="utf-8")
    return path


def write_parquet(df, out_dir, partition_cols=None, compression: str = "snappy"):
    """Пишу данные в Parquet с партиционированием и сжатием."""
    writer = df.write.mode("overwrite").option("compression", compression)
    if partition_cols:
        writer = writer.partitionBy(*partition_cols)
    writer.parquet(str(out_dir))


def etl_pipeline(spark: SparkSession, raw_path, out_dir, report_path=None) -> dict:
    """Полный ETL: чтение -> очистка -> кэш -> запись в Parquet.

    Возвращаю отчёт со временем этапов, размерами данных и числом партиций.
    """
    report: dict = {"stages": {}}
    t0 = time.time()

    df_raw = read_raw(spark, raw_path)
    rows_raw = df_raw.count()
    report["stages"]["read"] = {"rows": rows_raw, "sec": round(time.time() - t0, 2)}

    t1 = time.time()
    df_clean = clean(df_raw)
    df_clean = df_clean.select(*FEATURE_COLS, TARGET_COL)
    # кеширование с выгрузкой на диск: полный датасет (69 млн строк) не всегда
    # помещается в память JVM целиком, MEMORY_AND_DISK работает устойчивее
    from pyspark import StorageLevel

    df_clean.persist(StorageLevel.MEMORY_AND_DISK)
    rows_clean = df_clean.count()  # действие: кэш заполняется здесь
    report["stages"]["clean_and_cache"] = {"rows": rows_clean, "sec": round(time.time() - t1, 2)}
    report["rows_removed"] = rows_raw - rows_clean

    t2 = time.time()
    dag_path = (
        Path(report_path).parent / "spark_dag.txt" if report_path else RESULTS_DIR / "spark_dag.txt"
    )
    save_dag(df_clean, dag_path)
    report["stages"]["dag"] = {"path": str(dag_path), "sec": round(time.time() - t2, 2)}

    t3 = time.time()
    write_parquet(df_clean, out_dir, partition_cols=PARTITION_COLS)
    report["stages"]["write_parquet"] = {
        "out_dir": str(out_dir),
        "sec": round(time.time() - t3, 2),
        "partition_cols": PARTITION_COLS,
        "compression": "snappy",
        "format": "parquet",
    }

    df_clean.unpersist()

    out = Path(out_dir)
    parquet_files = list(out.rglob("*.parquet"))
    report["out_files"] = len(parquet_files)
    report["out_bytes"] = sum(f.stat().st_size for f in parquet_files)
    report["total_sec"] = round(time.time() - t0, 2)

    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return report
