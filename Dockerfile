FROM python:3.11-slim

WORKDIR /app

# Install minimal build deps needed for many wheels (TensorFlow may still require more on some platforms)
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Upgrade packaging tools then install requirements
RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1

# Document exposed port (container runs on 8000)
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
