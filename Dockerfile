# Образ для воспроизведения пайплайна: Python + Java 17 (нужна для PySpark)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
COPY data/README.md data/README.md

# Каталоги для данных и результатов монтируются при запуске
CMD ["python", "-m", "src.main", "--skip-gen"]
