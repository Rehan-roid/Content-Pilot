FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY backend ./backend
# The M1/M2 adapters import these from the repository, not from a package:
# without them a container silently degrades to the local fallback engines.
COPY ai-engine ./ai-engine
COPY intelligence ./intelligence
COPY recommendation-engine ./recommendation-engine
COPY ml-engine ./ml-engine

RUN pip install --no-cache-dir -e .

RUN mkdir -p /app/var/data /app/var/models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
