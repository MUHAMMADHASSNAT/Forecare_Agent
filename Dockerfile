# Optional live API (Render or Hugging Face Spaces). The website itself is static.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY config config
COPY src src
COPY api api
COPY data/processed data/processed
COPY models/demo_forecasts.npz models/demo_forecasts.npz
ENV DATABASE_PATH=/tmp/forecare.db PORT=7860
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
