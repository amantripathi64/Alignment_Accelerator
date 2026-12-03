# Generic container (Azure App Service / Container Apps, AWS App Runner / ECS, GCP Cloud Run...)
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Per-run output folders live in /tmp and are cleaned after 24 h
ENV TERRITORY_OUTPUT_DIR=/tmp/territory_outputs \
    TERRITORY_OUTPUT_TTL_HOURS=24 \
    PYTHONUNBUFFERED=1

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
