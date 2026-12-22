FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

# CPU-only torch first (much smaller than the default build)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ ./src/
COPY configs/ ./configs/
COPY data/raw/ ./data/raw/
COPY data/scope/ ./data/scope/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "finguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]