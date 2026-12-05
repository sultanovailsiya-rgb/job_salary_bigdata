# Запуск обучения на другом компьютере

Инструкция для запуска пайплайна на компьютере с большими вычислительными
мощностями. Всё воспроизводимо: seed зафиксирован, данные и код идентичны
рабочей машине.

## Что нужно от вас

На компьютере должны быть установлены:

1. **Python 3.11–3.13** (проверка: `python --version`);
2. **Java 17** (проверка: `java -version`). Если нет — на Windows проще всего
   через winget: `winget install EclipseAdoptium.Temurin.17.JDK`,
   на Linux: `sudo apt install openjdk-17-jdk`;
3. около **10 ГБ свободного места** (данные 5 ГБ + обработанные копии).

## Файлы

| Архив | Содержимое |
|---|---|
| `job_salary_bigdata_code.zip` | код, тесты, README, исходный датасет Kaggle, утилиты Hadoop для Windows |
| `job_salary_bigdata_data.zip` | расширенный датасет `jobs_big.csv` (70 млн строк, 5 ГБ) |

## Шаги

### 1. Распаковать

Оба архива распаковать в одну папку `job_salary_bigdata` (архив данных кладёт
файл в `data/jobs_big.csv` — уже внутри архива есть нужная вложенность):

```
job_salary_bigdata/
├── data/jobs_big.csv        # из архива данных
├── src/                     # из архива кода
├── tests/
├── requirements.txt
└── tools/hadoop/            # утилиты Hadoop (для Windows)
```

Если архив с данными распаковать некуда или он не нужен — датасет можно
перегенерировать самостоятельно (займёт около 5 минут):

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt       # на Windows: .venv\Scripts\pip
.venv/bin/python -m src.data_gen
```

### 2. Настроить окружение

```bash
python -m venv .venv

# Linux / macOS
.venv/bin/pip install -r requirements.txt

# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Только для Windows:** Spark требует утилиты Hadoop. В архиве кода они уже
лежат в `tools/hadoop/bin` (`winutils.exe`, `hadoop.dll`). Перед запуском
задайте переменные окружения (в том окне терминала, откуда запускаете):

```bash
# в Git Bash / MSYS
export HADOOP_HOME="$(pwd)/tools/hadoop"
export PATH="$PATH:$HADOOP_HOME/bin"

# в PowerShell
$env:HADOOP_HOME = "$PWD\tools\hadoop"
$env:PATH += ";$env:HADOOP_HOME\bin"
```

На Linux переменная `HADOOP_HOME` не нужна.

### 3. Запустить

```bash
# Вариант А (основной): полный объём данных, без кросс-валидации
.venv/bin/python -m src.main --skip-gen --no-cv

# Вариант Б: полный объём с кросс-валидацией (3 фолда) — значительно дольше,
# но параметры модели подбираются автоматически
.venv/bin/python -m src.main --skip-gen

# Вариант В (быстрая проверка): обучение на выборке 5 млн строк без CV
.venv/bin/python -m src.main --skip-gen --sample 5000000 --no-cv
```

На Windows вместо `.venv/bin/python` используйте `.venv\Scripts\python.exe`.

Первым шагом `src.main` выполнит ETL (чтение CSV 5 ГБ, очистка, запись
Parquet) — на обычной машине это 2–5 минут. Дальше идёт обучение: на полном
объёме это часы (ориентир по слабой машине: без CV около 8 часов, с CV около
суток; мощный компьютер сократит это в несколько раз).

Дополнительно можно прогнать тесты и стиль (не обязательно):

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m black src tests && .venv/bin/python -m flake8 src tests
```

### 4. Что вернуть обратно

Скопировать и передать:

- папку `results/` целиком (метрики, отчёт ETL, важность признаков, примеры
  предсказаний, замеры ресурсов и все графики `results/plots/`);
- файл `models/gbt_model/` — не обязательно (он пересоздаётся), но полезно
  как артефакт;
- консольный лог запуска (перенаправьте вывод в файл:
  `... -m src.main --skip-gen --no-cv 2>&1 | tee run.log`).

В `results/metrics.json` окажутся метрики всех трёх моделей (baseline,
линейная регрессия, градиентный бустинг), время обучения и параметры — этого
достаточно для отчёта.
