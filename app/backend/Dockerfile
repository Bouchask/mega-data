FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    NLTK_DATA=/usr/local/share/nltk_data \
    PYTHONPATH=/workspace \
    DJANGO_SETTINGS_MODULE=bbc_app.settings \
    DJANGO_DEBUG=false \
    SPARK_DRIVER_MEMORY=1g \
    SPARK_LOCAL_DIRS=/tmp/spark \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

RUN python -c "import nltk; [nltk.download(name, download_dir='/usr/local/share/nltk_data', quiet=True) for name in ('wordnet', 'omw-1.4', 'averaged_perceptron_tagger_eng')]"

COPY . /workspace

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /tmp/spark \
    && chown appuser:appuser /tmp/spark
USER appuser

WORKDIR /tmp/spark
EXPOSE 8000

CMD ["sh", "-c", "gunicorn bbc_app.wsgi:application --chdir /workspace --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 180"]
