"""Смоук-тест пайплайна на малом сэмпе: генерация -> ETL -> модель -> графики.

Запуск: python scripts/smoke_test.py (из корня проекта, с активированным venv).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_gen import generate_big_csv  # noqa: E402
from src.etl_spark import etl_pipeline, get_spark_session  # noqa: E402
from src.model import train_and_evaluate  # noqa: E402
from src.monitoring import ResourceMonitor  # noqa: E402

SCRATCH = Path("D:/hermes/cache/scratch/smoke_job_salary")
SCRATCH.mkdir(parents=True, exist_ok=True)

SMALL_CSV = SCRATCH / "small.csv"
PARQUET_DIR = SCRATCH / "parquet"
REPORT = SCRATCH / "etl_report.json"

print("1. Генерация малого сэмпла (300k строк)...")
gen = generate_big_csv(target_rows=300_000, out_path=SMALL_CSV, chunk_rows=150_000)
print("   ", gen)

print("2. Spark ETL...")
monitor = ResourceMonitor(interval=0.5).start()
spark = get_spark_session("smoke")
spark.sparkContext.setLogLevel("ERROR")
try:
    report = etl_pipeline(spark, SMALL_CSV, PARQUET_DIR, report_path=REPORT)
    print("   ", {k: v for k, v in report.items() if k != "stages"})
    print("    stages:", report["stages"])

    print("3. Обучение моделей...")
    df = spark.read.parquet(str(PARQUET_DIR))
    df.cache()
    df.count()
    metrics = train_and_evaluate(df)
    print("    models:", {k: v for k, v in metrics["models"].items()})
finally:
    spark.stop()
samples = monitor.stop()
monitor.save(SCRATCH / "resources.json")
print(f"   ресурсов замеров: {len(samples)}")

print("4. Графики...")
import pandas as pd  # noqa: E402

from src.visualization import (  # noqa: E402
    plot_feature_importance,
    plot_models_comparison,
    plot_predictions,
    plot_resources,
    plot_salary_distribution,
    plot_salary_vs_experience,
)

raw = pd.read_csv(SMALL_CSV)
p1 = plot_salary_distribution(raw, SCRATCH / "salary_distribution.png")
p2 = plot_salary_vs_experience(raw, SCRATCH / "salary_vs_experience.png")
p3 = plot_models_comparison(SCRATCH / "models_comparison.png")
p4 = plot_feature_importance(SCRATCH / "feature_importance.png")
p5 = plot_resources(SCRATCH / "resources.png", samples=samples)
preds = pd.read_csv("results/sample_predictions.csv")
p6 = plot_predictions(preds, SCRATCH / "actual_vs_predicted.png")
print("   графики:", [p.name for p in [p1, p2, p3, p4, p5, p6]])
print("SMOKE_OK")
