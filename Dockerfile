FROM python:3.10-slim

WORKDIR /app

# Встановлення системних утиліт (git — для фіксації хешу коміту в MLflow)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Інсталяція Python-залежностей із зафіксованими версіями
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копіювання коду експерименту (дані монтуються томом data/, керуються DVC)
COPY train.py .

ENV PYTHONHASHSEED=42 \
    MLFLOW_TRACKING_URI=file:/app/mlruns

CMD ["python", "train.py"]
