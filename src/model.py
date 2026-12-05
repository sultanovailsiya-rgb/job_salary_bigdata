"""Обучение модели на больших данных: Spark MLlib, кросс-валидация, метрики.

Я сравниваю три подхода, чтобы показать, что выбранная модель — не случайность:
- baseline: постоянное предсказание (медиана зарплаты);
- линейная регрессия (LinearRegression);
- градиентный бустинг (GBTRegressor) — финальная модель.

Все модели обучаются на одних и тех же данных и оцениваются на одной тестовой
выборке, поэтому сравнение честное.
"""

import json
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from src.config import (
    CV_FOLDS,
    LEARNING_RATE,
    MAX_DEPTH,
    MODELS_DIR,
    N_ESTIMATORS,
    RESULTS_DIR,
    SEED,
    TARGET_COL,
    TEST_SIZE,
)
from src.features import prepare_dataset


def split_data(df):
    """Делю данные на обучающую и тестовую выборки (фиксированное зерно)."""
    return df.randomSplit([1 - TEST_SIZE, TEST_SIZE], seed=SEED)


def regression_metrics(predictions, evaluator_rmse) -> dict:
    """Считаю метрики: RMSE, MAE, R2 и MAPE.

    MAPE и R2 считаю вручную через DataFrame — в Spark MLlib готового MAPE нет.
    """
    evaluator_mae = RegressionEvaluator(
        labelCol=TARGET_COL, predictionCol="prediction", metricName="mae"
    )
    evaluator_r2 = RegressionEvaluator(
        labelCol=TARGET_COL, predictionCol="prediction", metricName="r2"
    )

    rmse = evaluator_rmse.evaluate(predictions)
    mae = evaluator_mae.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)

    row = predictions.selectExpr(
        f"avg(abs(prediction - {TARGET_COL}) / {TARGET_COL}) as mape",
        "count(*) as n",
    ).first()
    mape = float(row["mape"]) * 100.0

    return {
        "RMSE (среднеквадратичная ошибка)": round(float(rmse), 2),
        "MAE (средняя абсолютная ошибка)": round(float(mae), 2),
        "R2 (коэффициент детерминации)": round(float(r2), 4),
        "MAPE (средняя абсолютная ошибка в процентах)": round(mape, 2),
        "n_test": int(row["n"]),
    }


def train_baseline(train, test, evaluator_rmse) -> dict:
    """Baseline: предсказываем медиану зарплаты обучающей выборки."""
    median = train.approxQuantile(TARGET_COL, [0.5], 0.01)[0]
    pred = test.withColumn("prediction", F.lit(float(median)))
    return regression_metrics(pred, evaluator_rmse)


def train_linear(train, test, evaluator_rmse) -> dict:
    """Линейная регрессия — быстрая модель для сравнения."""
    lr = LinearRegression(featuresCol="features", labelCol=TARGET_COL, maxIter=50, regParam=0.1)
    t0 = time.time()
    model = lr.fit(train)
    fit_sec = round(time.time() - t0, 2)
    metrics = regression_metrics(model.transform(test), evaluator_rmse)
    metrics["fit_sec"] = fit_sec
    return metrics


def train_gbt(train, test, evaluator_rmse, use_cv: bool = True) -> tuple:
    """Градиентный бустинг — финальная модель.

    С use_cv=True подбираю параметры кросс-валидацией (3 фолда), это дольше.
    С use_cv=False обучаю сразу с параметрами из config — в разы быстрее,
    полезно при запуске на полном объёме данных.

    Возвращаю метрики, параметры и саму модель.
    """
    gbt = GBTRegressor(featuresCol="features", labelCol=TARGET_COL, seed=SEED)

    if not use_cv:
        gbt = gbt.setMaxIter(N_ESTIMATORS).setMaxDepth(MAX_DEPTH).setStepSize(LEARNING_RATE)
        t0 = time.time()
        best = gbt.fit(train)
        fit_sec = round(time.time() - t0, 2)
        metrics = regression_metrics(best.transform(test), evaluator_rmse)
        metrics["fit_sec"] = fit_sec
    else:
        grid = (
            ParamGridBuilder()
            .addGrid(gbt.maxDepth, [MAX_DEPTH])
            .addGrid(gbt.maxIter, [N_ESTIMATORS])
            .addGrid(gbt.stepSize, [LEARNING_RATE])
            .build()
        )

        cv = CrossValidator(
            estimator=gbt,
            estimatorParamMaps=grid,
            evaluator=evaluator_rmse,
            numFolds=CV_FOLDS,
            seed=SEED,
            parallelism=2,
        )

        t0 = time.time()
        cv_model = cv.fit(train)
        fit_sec = round(time.time() - t0, 2)

        best = cv_model.bestModel
        metrics = regression_metrics(cv_model.transform(test), evaluator_rmse)
        metrics["fit_sec"] = fit_sec

    params = {
        "maxIter (число деревьев)": int(best.getMaxIter()),
        "maxDepth (глубина дерева)": int(best.getMaxDepth()),
        "stepSize (скорость обучения)": float(best.getStepSize()),
    }
    return metrics, params, best


def extract_feature_importance(model, df) -> dict:
    """Агрегирую важности признаков из модели по исходным колонкам.

    Вектор features собран из блоков (числовые колонки и one-hot группы),
    поэтому я читаю метаданные колонки features, сопоставляю их с важностями
    дерева и суммирую вклад всех колонок одного исходного признака.
    """
    import re

    attrs = df.schema["features"].metadata["ml_attr"]["attrs"]
    flat = []
    for group in attrs.values():
        flat.extend(group)
    flat.sort(key=lambda a: a["idx"])

    importances = list(model.featureImportances)

    agg: dict = {}
    for attr, imp in zip(flat, importances):
        name = attr["name"]
        base = re.sub(r"_(idx|oh)_?[0-9]*$", "", name)
        base = re.sub(r"_[0-9]+$", "", base)
        agg[base] = agg.get(base, 0.0) + float(imp)

    total = sum(agg.values()) or 1.0
    return {k: round(v / total, 4) for k, v in sorted(agg.items(), key=lambda kv: -kv[1])}


def train_and_evaluate(df_raw, sample_rows: int | None = None, use_cv: bool = True) -> dict:
    """Полный цикл: признаки -> разбиение -> три модели -> метрики -> сохранение.

    sample_rows — необязательное ограничение объёма данных для обучения:
    беру детерминированную выборку из датасета, чтобы ускорить запуск на
    полном объёме (сэмплирование описывается в отчёте).
    """
    t_total = time.time()

    if sample_rows:
        total = df_raw.count()
        fraction = min(1.0, sample_rows / total)
        df_raw = df_raw.sample(withReplacement=False, fraction=fraction, seed=SEED)
        # после сэмплирования данных в партициях мало, а накладные расходы
        # на каждую задачу остаются — укрупняю партиции, иначе обучение
        # тратит время на запуск тысяч мелких задач
        df_raw = df_raw.coalesce(8)

    df = prepare_dataset(df_raw)
    train, test = split_data(df)

    # Кеширование с выгрузкой на диск вместо cache(): на полном объёме
    # (69 млн строк) обе выборки целиком в память JVM не помещаются, из-за чего
    # обучение падало с OutOfMemoryError. MEMORY_AND_DISK держит в памяти сколько
    # влезает, остальное выгружает во временные файлы — работает медленнее,
    # но устойчиво на любой машине.
    from pyspark import StorageLevel

    train.persist(StorageLevel.MEMORY_AND_DISK)
    test.persist(StorageLevel.MEMORY_AND_DISK)
    train.count()
    test.count()

    evaluator_rmse = RegressionEvaluator(
        labelCol=TARGET_COL, predictionCol="prediction", metricName="rmse"
    )

    result: dict = {"models": {}}
    result["models"]["Baseline (медиана)"] = train_baseline(train, test, evaluator_rmse)
    result["models"]["LinearRegression"] = train_linear(train, test, evaluator_rmse)

    gbt_metrics, gbt_params, best_model = train_gbt(train, test, evaluator_rmse, use_cv=use_cv)
    result["models"]["GBTRegressor (финальная)"] = {**gbt_metrics, "params": gbt_params}
    result["best_model"] = "GBTRegressor (финальная)"

    importance = extract_feature_importance(best_model, df)
    imp_path = RESULTS_DIR / "feature_importance.json"
    imp_path.write_text(json.dumps(importance, indent=2, ensure_ascii=False), encoding="utf-8")

    pred_path = RESULTS_DIR / "sample_predictions.csv"
    (
        best_model.transform(test)
        .select(TARGET_COL, "prediction")
        .limit(1000)
        .toPandas()
        .to_csv(pred_path, index=False)
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model.write().overwrite().save(str(MODELS_DIR / "gbt_model"))

    result["total_sec"] = round(time.time() - t_total, 2)

    out = RESULTS_DIR / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    train.unpersist()
    test.unpersist()
    return result
