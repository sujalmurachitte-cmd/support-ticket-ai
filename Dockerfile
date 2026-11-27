FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# code, knowledge base, synthetic data generator
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY knowledge_base/ knowledge_base/
COPY data/generate_synthetic_data.py data/generate_synthetic_data.py

# Build the (synthetic) dataset and train the pipelines inside the image, so the
# image is reproducible and never depends on locally pickled artefacts.
RUN python data/generate_synthetic_data.py && python -m src.train

RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /app
USER appuser

# Cloud platforms (Render, Railway, Cloud Run, ...) inject $PORT
ENV PORT=8000
EXPOSE 8000 8501

# Default: the API. Override the command to run the dashboard (see docker-compose.yml).
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
