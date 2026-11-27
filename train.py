"""Відтворюваний обчислювальний експеримент (ПР6): класифікація текстильних матеріалів
за ознаками мікрозображень (заморожені ResNet-18 / EfficientNet-B0, ImageNet) із трекінгом у MLflow.

Дані: data/textile_features.npz (під контролем DVC) — 756 мікрозображень, 3 класи вмісту бавовни.
Запуск:  python train.py                      # усі конфігурації
         python train.py --only rf_baseline   # одна конфігурація
Трекінг: змінна MLFLOW_TRACKING_URI (за замовчуванням ./mlruns; у docker-compose — http://mlflow:5000).
"""
import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time

import mlflow
import mlflow.sklearn
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA = os.environ.get("DATA_PATH", "data/textile_features.npz")

CONFIGS = {
    # назва запуску: (ознаки, модель, гіперпараметри)
    "rf_baseline": ("resnet18", "random_forest", {"n_estimators": 100, "max_depth": 5}),
    "logreg_resnet18": ("resnet18", "logreg", {"C": 0.5, "max_iter": 3000}),
    "logreg_efficientnet_b0": ("efficientnet_b0", "logreg", {"C": 0.5, "max_iter": 3000}),
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


def build(kind: str, params: dict):
    if kind == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
    return make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED, **params))


def run(name: str, data: dict) -> dict:
    feats, kind, params = CONFIGS[name]
    X, y = data[feats], data["y"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"features": feats, "model": kind, "random_state": SEED, "test_size": 0.2, **params})
        mlflow.set_tags({"git_commit": git_commit(), "dataset_md5": md5(DATA), "python": platform.python_version(),
                         "sklearn": sklearn.__version__, "task": "textile cotton-content classification"})
        set_seed()
        model = build(kind, params)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0
        pred = model.predict(X_te)
        metrics = {"f1_macro": f1_score(y_te, pred, average="macro"),
                   "f1_weighted": f1_score(y_te, pred, average="weighted"),
                   "accuracy": accuracy_score(y_te, pred), "train_time_s": train_time}
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"labels": [str(c) for c in data["classes"]],
                         "confusion_matrix": confusion_matrix(y_te, pred).tolist()}, "confusion_matrix.json")
        mlflow.sklearn.log_model(model, "model")
    print(f"{name:<24} f1_macro={metrics['f1_macro']:.4f} accuracy={metrics['accuracy']:.4f} t={train_time:.2f}s")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CONFIGS))
    args = ap.parse_args()
    set_seed()
    data = dict(np.load(DATA))
    mlflow.set_experiment("reproducibility-benchmark")
    results = {n: run(n, data) for n in ([args.only] if args.only else CONFIGS)}
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
