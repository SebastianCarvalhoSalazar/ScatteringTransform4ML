# Inference image for the Streamlit prediction app (and the wst4ml CLI).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -r requirements.txt && pip install --no-deps . \
    && useradd --create-home --uid 1000 app

COPY apps ./apps
COPY .streamlit ./.streamlit
COPY configs ./configs
COPY models ./models
# The dataset is only needed for the "test samples" toggle and for retraining.
COPY data/raw ./data/raw
# Experiment figures shown in «Modelo y evaluación» (small; optional)
COPY reports ./reports

USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "apps/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
