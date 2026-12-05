"""Точка входа: полный пайплайн от данных до метрик и графиков.

Запуск локально:
    python -m src.main

Порядок шагов:
1. генерация расширенного датасета (если файла ещё нет);
2. ETL на Spark: чтение CSV -> очистка -> кэш -> Parquet с партиционированием;
3. feature engineering и обучение моделей;
4. метрики, важность признаков, графики и мониторинг ресурсов.

В DataSphere тот же код запускается в ноутбуке — отличается только создание
Spark-сессии (local[*] вместо кластера).
"""

import json
import time

from src.config import BIG_DATA_CSV, PLOTS_DIR, RAW_CSV, RESULTS_DIR
from src.etl_spark import etl_pipeline, get_spark_session
from src.model import train_and_evaluate
from src.monitoring import ResourceMonitor
from src.visualization import (
    plot_feature_importance,
    plot_models_comparison,
    plot_resources,
    plot_salary_distribution,
    plot_salary_vs_experience,
)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Пайплайн предсказания зарплаты на больших данных")
    parser.add_argument(
        "--etl-only", action="store_true", help="выполнить только ETL (без обучения)"
    )
    parser.add_argument(
        "--skip-gen", action="store_true", help="не генерировать данные, даже если файла нет"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="обучить на выборке указанного объёма строк (быстрее полного объёма)",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="обучить градиентный бустинг без кросс-валидации (значительно быстрее)",
    )
    args = parser.parse_args()

    t0 = time.time()
    monitor = ResourceMonitor(interval=1.0).start()

    # 1. Данные
    if not BIG_DATA_CSV.exists():
        if args.skip_gen:
            raise FileNotFoundError(f"Датасет не найден: {BIG_DATA_CSV}")
        from src.data_gen import generate_big_csv

        print("Генерирую расширенный датасет...")
        gen_info = generate_big_csv()
        (RESULTS_DIR / "generation.json").write_text(
            json.dumps(gen_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        print(f"Использую существующий датасет: {BIG_DATA_CSV}")

    # 2. ETL на Spark
    spark = get_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    try:
        print("Запускаю ETL на Spark...")
        etl_report = etl_pipeline(
            spark,
            raw_path=BIG_DATA_CSV,
            out_dir=RAW_CSV.parent / "jobs_parquet",
            report_path=RESULTS_DIR / "etl_report.json",
        )
        print(f"ETL завершён: {etl_report['rows_removed']} строк отфильтровано")

        if args.etl_only:
            print("Режим --etl-only: обучение пропущено.")
            monitor.stop()
            monitor.save()
            return

        # 3. Обучение
        print("Обучаю модели...")
        df_parquet = spark.read.parquet(str(RAW_CSV.parent / "jobs_parquet"))
        df_parquet.cache()
        df_parquet.count()

        metrics = train_and_evaluate(df_parquet, sample_rows=args.sample, use_cv=not args.no_cv)
        print(f"Лучшая модель: {metrics['best_model']}")

        # 4. Графики факт/прогноз строю по сохранённым примерам предсказаний
        import pandas as pd

        preds = pd.read_csv(RESULTS_DIR / "sample_predictions.csv")
    finally:
        spark.stop()

    monitor.stop()
    monitor.save()

    # 5. Визуализации (построение по сохранённым результатам)
    print("Строю графики...")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_CSV, nrows=200_000)
    plot_salary_distribution(raw)
    plot_salary_vs_experience(raw)
    plot_models_comparison()
    plot_feature_importance()
    plot_resources()
    from src.visualization import plot_predictions

    plot_predictions(preds)

    total = round(time.time() - t0, 1)
    print(f"Готово. Общее время: {total} с. Результаты в {RESULTS_DIR}")


if __name__ == "__main__":
    main()
