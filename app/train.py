from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import Settings


MODEL_FILENAME = "model.joblib"
META_FILENAME = "model_meta.json"


def _read_csv(settings: Settings, name: str) -> pd.DataFrame:
    path = settings.processed_dir / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def build_training_frame(settings: Settings) -> pd.DataFrame:
    platos = _read_csv(settings, "platos")
    valoraciones = _read_csv(settings, "valoraciones")

    if platos.empty:
        raise RuntimeError(
            "No hay datos suficientes: data/processed/platos.csv está vacío. "
            "Revisa que el backend tenga platos cargados y que /api/platos devuelva datos."
        )
    if valoraciones.empty:
        raise RuntimeError(
            "No hay datos suficientes: data/processed/valoraciones.csv está vacío. "
            "Revisa que el backend tenga valoraciones cargadas y que /api/valoraciones devuelva datos."
        )

    # Asegurar dtypes
    for col in ["idPlato", "idRestaurante", "puntuacion"]:
        if col in valoraciones.columns:
            valoraciones[col] = pd.to_numeric(valoraciones[col], errors="coerce")

    # Target por (restaurante, plato)
    agg = (
        valoraciones.dropna(subset=["idPlato", "idRestaurante", "puntuacion"])
        .groupby(["idRestaurante", "idPlato"], as_index=False)
        .agg(n_valoraciones=("puntuacion", "size"), mean_puntuacion=("puntuacion", "mean"), sum_puntuacion=("puntuacion", "sum"))
    )

    global_mean = float(valoraciones["puntuacion"].dropna().mean())
    m = float(settings.bayes_m)
    agg["bayes_mean"] = (agg["sum_puntuacion"] + m * global_mean) / (agg["n_valoraciones"] + m)

    # Stats globales por plato/restaurante
    dish_stats = (
        valoraciones.dropna(subset=["idPlato", "puntuacion"])
        .groupby("idPlato", as_index=False)
        .agg(dish_n=("puntuacion", "size"), dish_mean=("puntuacion", "mean"))
    )
    rest_stats = (
        valoraciones.dropna(subset=["idRestaurante", "puntuacion"])
        .groupby("idRestaurante", as_index=False)
        .agg(rest_n=("puntuacion", "size"), rest_mean=("puntuacion", "mean"))
    )

    df = agg.merge(dish_stats, on="idPlato", how="left").merge(rest_stats, on="idRestaurante", how="left")

    # Enriquecer con features del plato
    platos_feat = platos.rename(
        columns={
            "id": "idPlato",
            "nombre": "plato_nombre",
            "categoria": "plato_categoria",
            "tipoCocina": "plato_tipoCocina",
        }
    )[["idPlato", "plato_nombre", "plato_categoria", "plato_tipoCocina"]]

    df = df.merge(platos_feat, on="idPlato", how="left")

    # Rellenos
    for col in ["plato_nombre", "plato_categoria", "plato_tipoCocina"]:
        df[col] = df[col].fillna("")

    for col in ["dish_n", "dish_mean", "rest_n", "rest_mean"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    df["global_mean"] = global_mean

    # etiqueta
    df["y"] = df["bayes_mean"].astype(float)

    return df


def train_model(settings: Settings) -> dict[str, Any]:
    df = build_training_frame(settings)

    feature_cols = [
        "idRestaurante",
        "plato_categoria",
        "plato_tipoCocina",
        "plato_nombre",
        "n_valoraciones",
        "dish_n",
        "dish_mean",
        "rest_n",
        "rest_mean",
        "global_mean",
    ]

    X = df[feature_cols]
    y = df["y"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["idRestaurante", "plato_categoria", "plato_tipoCocina"]),
            ("name", TfidfVectorizer(min_df=1, ngram_range=(1, 2)), "plato_nombre"),
        ],
        remainder="passthrough",
        sparse_threshold=0.3,
    )

    model = Ridge(alpha=1.0, random_state=42)
    pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])

    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = settings.models_dir / MODEL_FILENAME
    joblib.dump(pipe, model_path)

    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "mae": mae,
        "n_rows": int(df.shape[0]),
        "feature_cols": feature_cols,
        "api_base_url": settings.api_base_url,
        "bayes_m": settings.bayes_m,
    }
    (settings.models_dir / META_FILENAME).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"model_path": str(model_path), "meta": meta}
