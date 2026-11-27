# Reproducible Research Artifact: класифікація текстилю за мікрозображеннями

Відтворюваний пакет обчислювального експерименту (Практична робота 6, «Методологія та організація наукових досліджень», ХНУ).
Задача — визначити вміст бавовни в тканині (30–50 %, 50–70 %, 70–100 %) за мікрозображенням, щоб обрати спосіб вторинної переробки.

| Компонент | Файл |
|---|---|
| Код експерименту з трекінгом MLflow | `train.py` |
| Зафіксовані залежності | `requirements.txt` |
| Ізольоване середовище | `Dockerfile` |
| Експеримент + сервер MLflow одним запуском | `docker-compose.yml` |
| Версіонування датасету | `data/textile_features.npz.dvc` (DVC) |
| Метадані для Zenodo (DOI) | `zenodo.json` |

## Дані

`data/textile_features.npz` — ознаки 756 мікрозображень (512 ознак ResNet-18 і 1280 ознак EfficientNet-B0, ImageNet, заморожені), мітки `y` і назви класів.
Файл не зберігається в Git: у репозиторії лише DVC-вказівник `textile_features.npz.dvc` з MD5-хешем.

```bash
dvc pull            # завантажити датасет із DVC-сховища (remote налаштовується в .dvc/config)
```

## Відтворення в один клік (Docker Compose)

```bash
git clone https://github.com/pi4pai/reproducible-experiment.git
cd reproducible-experiment
dvc pull
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up --build --abort-on-container-exit experiment
```

Compose піднімає сервер MLflow (http://localhost:5000) і контейнер експерименту; після завершення результати видно в MLflow UI, а підсумкові метрики — в `outputs/metrics.json`.

## Запуск лише контейнера

```bash
docker build -t cs-experiment:v1.0 .
docker run --rm -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/mlruns:/app/mlruns" cs-experiment:v1.0
mlflow ui --port 5000
```

## Запуск без Docker

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
mlflow ui --port 5000
```

## Очікувані результати (seed = 42, test 20 %)

| Запуск | Ознаки | Модель | macro-F1 | Accuracy |
|---|---|---|---|---|
| rf_baseline | ResNet-18 | RandomForest (100 дерев, depth 5) | 0.8946 | 0.8947 |
| logreg_resnet18 | ResNet-18 | LogisticRegression (C = 0.5) | 0.8357 | 0.8355 |
| logreg_efficientnet_b0 | EfficientNet-B0 | LogisticRegression (C = 0.5) | 0.8423 | 0.8421 |

Два послідовні прогони дають тотожні метрики (Repeatability); змінюється лише час навчання.

## Відтворюваність

* seed = 42 для `random`, `numpy` і всіх моделей; `PYTHONHASHSEED=42` у контейнері;
* MLflow фіксує гіперпараметри, метрики, хеш Git-коміту, MD5 датасету, версії Python і scikit-learn, матрицю помилок і модель;
* рівень за ACM — Reproducibility: незалежна група отримує ті самі метрики з цього пакета.

## Ліцензія

Код — MIT (див. `LICENSE`). Цитування — через DOI Zenodo після публікації релізу v1.0.0.
