"""Генерация схем проекта в PNG (Graphviz) для отчёта и презентации.

Запуск: python scripts/make_diagrams.py (нужен установленный Graphviz).
Схемы сохраняются в docs/: architecture.png и etl_pipeline.png.
"""

from pathlib import Path

from graphviz import Digraph

DOCS = Path(__file__).resolve().parent.parent / "docs"


def architecture() -> Digraph:
    """Схема распределённой архитектуры обработки данных (один узел вычислений)."""
    g = Digraph("architecture", format="png")
    g.attr(rankdir="LR", fontname="Arial", bgcolor="white")
    g.attr(
        "node",
        fontname="Arial",
        fontsize="11",
        shape="box",
        style="rounded,filled",
        fillcolor="#EAF2FB",
        color="#4C72B0",
    )
    g.attr("edge", fontname="Arial", fontsize="9", color="#4C72B0")

    g.node("kaggle", "Kaggle\nJob Salary Prediction Dataset\n250 тыс. строк, CSV")
    g.node("gen", "Генератор данных\nбутстрап + шум\n70 млн строк")
    g.node("raw", "data/ (хранилище объектов)\nraw/jobs_big.csv\n5,07 ГБ")
    g.node(
        "spark",
        "Apache Spark\n(один узел: local[*])\nочистка, схема, кэш, DAG",
        fillcolor="#FCE8E6",
        color="#C44E52",
    )
    g.node("pq", "data/ (хранилище объектов)\nParquet + snappy\nпартиции location,\neducation_level\n624 МБ")
    g.node("ml", "Feature engineering\nSpark ML Pipeline")
    g.node("train", "Обучение моделей\nGBT / Linear / baseline\n55,4 млн строк")
    g.node(
        "art",
        "Артефакты\nmodels/, results/\nметрики, графики",
        fillcolor="#E8F5E9",
        color="#55A868",
    )

    g.edge("kaggle", "gen", label="скачивание")
    g.edge("gen", "raw", label="запись CSV")
    g.edge("raw", "spark", label="чтение с явной схемой")
    g.edge("spark", "pq", label="CSV → Parquet,\nсжатие, партиции")
    g.edge("pq", "ml", label="чтение партиций")
    g.edge("ml", "train")
    g.edge("train", "art", label="модель, метрики,\nMLflow")
    return g


def etl_pipeline() -> Digraph:
    """Схема ETL-пайплайна со всеми сервисами."""
    g = Digraph("etl", format="png")
    g.attr(rankdir="TB", fontname="Arial", bgcolor="white")
    g.attr(
        "node",
        fontname="Arial",
        fontsize="11",
        shape="box",
        style="rounded,filled",
        fillcolor="#FFF4E5",
        color="#CCB974",
    )
    g.attr("edge", fontname="Arial", fontsize="9", color="#8172B2")

    g.node("src", "Источник: Kaggle CSV", fillcolor="#EAF2FB", color="#4C72B0")
    g.node("load", "Скачивание в data/ (raw)")
    g.node("read", "Spark: чтение CSV\nс явной схемой (define_schema)")
    g.node("clean", "Очистка: пропуски,\nнеположительные зарплаты,\nвыбросы по 99-му перцентилю")
    g.node("cache", "Кеширование\n(df.cache)", fillcolor="#FCE8E6", color="#C44E52")
    g.node(
        "dag",
        "План запроса (DAG)\nresults/spark_dag.txt",
        shape="note",
        fillcolor="#F3E5F5",
        color="#8172B2",
    )
    g.node(
        "pq",
        "Запись Parquet:\nCSV → Parquet, snappy,\nпартиционирование",
        fillcolor="#E8F5E9",
        color="#55A868",
    )
    g.node("store", "data/ (processed)", fillcolor="#EAF2FB", color="#4C72B0")
    g.node("train", "Обучение моделей")
    g.node("out", "Артефакты: models/, results/", fillcolor="#E8F5E9", color="#55A868")

    g.edge("src", "load")
    g.edge("load", "read")
    g.edge("read", "clean")
    g.edge("clean", "cache")
    g.edge("cache", "dag", style="dashed", label="explain()")
    g.edge("cache", "pq")
    g.edge("pq", "store")
    g.edge("store", "train")
    g.edge("train", "out")
    return g


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    p1 = architecture().render(DOCS / "architecture", cleanup=True)
    p2 = etl_pipeline().render(DOCS / "etl_pipeline", cleanup=True)
    print("схемы сохранены:", p1, p2)
