from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pandas.errors import EmptyDataError

from .config import Settings


@dataclass(frozen=True)
class Prediction:
    idPlato: int
    nombre: str
    score: float
    n_valoraciones: int
    mean_puntuacion: float


def _read_csv(settings: Settings, name: str) -> pd.DataFrame:
    path = settings.processed_dir / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def load_model(settings: Settings):
    model_path = settings.models_dir / "model.joblib"
    if not model_path.exists():
        raise RuntimeError("No existe el modelo. Ejecuta el entrenamiento primero (train).")
    return joblib.load(model_path)


def _scheduled_plato_ids_for_week(settings: Settings, restaurante_id: int, week_start: date) -> set[int]:
    """Devuelve IDs de platos que aparecen en los menús diarios del restaurante en esa semana.

    Usa `data/processed/menus_diarios.csv` + (`menu_diario_platos.csv` o `menu_platos.csv`).
    Si no hay datos de menús, retorna set vacío.
    """

    menus = _read_csv(settings, "menus_diarios")
    if menus.empty:
        return set()

    if "fecha" in menus.columns:
        menus["fecha"] = pd.to_datetime(menus["fecha"], errors="coerce").dt.date

    if "idRestaurante" not in menus.columns or "fecha" not in menus.columns or "id" not in menus.columns:
        return set()

    week_end = week_start + timedelta(days=6)
    menus = menus.copy()
    menus["idRestaurante"] = pd.to_numeric(menus["idRestaurante"], errors="coerce")

    week_menus = menus[
        (menus["idRestaurante"] == int(restaurante_id))
        & (menus["fecha"].notna())
        & (menus["fecha"] >= week_start)
        & (menus["fecha"] <= week_end)
    ]

    if week_menus.empty:
        return set()

    menu_ids = set(pd.to_numeric(week_menus["id"], errors="coerce").dropna().astype(int).tolist())
    if not menu_ids:
        return set()

    rel = _read_csv(settings, "menu_diario_platos")
    if rel.empty:
        rel = _read_csv(settings, "menu_platos")
    if rel.empty:
        return set()

    if "idMenuDiario" not in rel.columns or "idPlato" not in rel.columns:
        return set()

    rel = rel.copy()
    rel["idMenuDiario"] = pd.to_numeric(rel["idMenuDiario"], errors="coerce")
    rel["idPlato"] = pd.to_numeric(rel["idPlato"], errors="coerce")
    rel = rel.dropna(subset=["idMenuDiario", "idPlato"])

    plato_ids = rel[rel["idMenuDiario"].astype(int).isin(menu_ids)]["idPlato"].astype(int)
    return set(plato_ids.tolist())


def predict_top_dishes(
    settings: Settings,
    restaurante_id: int,
    top_k: int | None = None,
    week_start: date | None = None,
) -> list[Prediction]:
    top_k = int(top_k or settings.top_k_default)

    model = load_model(settings)

    platos = _read_csv(settings, "platos")
    valoraciones = _read_csv(settings, "valoraciones")

    if platos.empty:
        raise RuntimeError("Faltan platos en data/processed/platos.csv")

    # Stats globales para features numéricas
    global_mean = float(valoraciones["puntuacion"].dropna().mean()) if not valoraciones.empty else 0.0

    dish_stats = pd.DataFrame(columns=["idPlato", "dish_n", "dish_mean"])
    if not valoraciones.empty:
        dish_stats = (
            valoraciones.dropna(subset=["idPlato", "puntuacion"])
            .groupby("idPlato", as_index=False)
            .agg(dish_n=("puntuacion", "size"), dish_mean=("puntuacion", "mean"))
        )

    rest_stats = pd.DataFrame([[restaurante_id, 0, global_mean]], columns=["idRestaurante", "rest_n", "rest_mean"])
    if not valoraciones.empty:
        tmp = (
            valoraciones.dropna(subset=["idRestaurante", "puntuacion"])
            .groupby("idRestaurante", as_index=False)
            .agg(rest_n=("puntuacion", "size"), rest_mean=("puntuacion", "mean"))
        )
        if (tmp["idRestaurante"] == restaurante_id).any():
            rest_stats = tmp[tmp["idRestaurante"] == restaurante_id]

    rest_n = float(rest_stats.iloc[0]["rest_n"]) if not rest_stats.empty else 0.0
    rest_mean = float(rest_stats.iloc[0]["rest_mean"]) if not rest_stats.empty else global_mean

    candidates = platos.rename(
        columns={
            "id": "idPlato",
            "nombre": "plato_nombre",
            "categoria": "plato_categoria",
            "tipoCocina": "plato_tipoCocina",
        }
    )[["idPlato", "plato_nombre", "plato_categoria", "plato_tipoCocina"]].copy()

    # Si se proporciona week_start, limitar candidatos a los platos programados esa semana.
    if week_start is not None:
        scheduled_ids = _scheduled_plato_ids_for_week(settings, restaurante_id=restaurante_id, week_start=week_start)
        if scheduled_ids:
            candidates = candidates[candidates["idPlato"].astype(int).isin(scheduled_ids)].copy()

    candidates["idRestaurante"] = int(restaurante_id)
    candidates = candidates.merge(dish_stats, on="idPlato", how="left")
    candidates["dish_n"] = candidates["dish_n"].fillna(0)
    candidates["dish_mean"] = candidates["dish_mean"].fillna(global_mean)
    candidates["rest_n"] = rest_n
    candidates["rest_mean"] = rest_mean
    candidates["global_mean"] = global_mean

    # n_valoraciones del par (restaurante, plato)
    n_pair = pd.DataFrame(columns=["idRestaurante", "idPlato", "n_valoraciones", "mean_puntuacion"])
    if not valoraciones.empty:
        n_pair = (
            valoraciones.dropna(subset=["idRestaurante", "idPlato", "puntuacion"])
            .groupby(["idRestaurante", "idPlato"], as_index=False)
            .agg(n_valoraciones=("puntuacion", "size"), mean_puntuacion=("puntuacion", "mean"))
        )
    candidates = candidates.merge(n_pair, on=["idRestaurante", "idPlato"], how="left")
    candidates["n_valoraciones"] = candidates["n_valoraciones"].fillna(0).astype(int)
    candidates["mean_puntuacion"] = candidates["mean_puntuacion"].fillna(global_mean)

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

    scores = model.predict(candidates[feature_cols])
    candidates["score"] = scores

    top = candidates.sort_values("score", ascending=False).head(top_k)

    preds: list[Prediction] = []
    for _, r in top.iterrows():
        preds.append(
            Prediction(
                idPlato=int(r["idPlato"]),
                nombre=str(r["plato_nombre"]),
                score=float(r["score"]),
                n_valoraciones=int(r["n_valoraciones"]),
                mean_puntuacion=float(r["mean_puntuacion"]),
            )
        )

    return preds
