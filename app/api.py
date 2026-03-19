from __future__ import annotations

from datetime import date, timedelta

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .config import get_settings
from .extract import extract_all
from .transform import transform_raw_to_csv
from .train import train_model
from .predict import Prediction, predict_top_dishes, _scheduled_plato_ids_for_week


app = FastAPI(title="MenuPredictor", version="0.1.0")


class PredictResponseItem(BaseModel):
    idPlato: int
    nombre: str
    score: float
    n_valoraciones: int
    mean_puntuacion: float


class PredictResponse(BaseModel):
    restaurante_id: int
    week_start: date
    top_k: int
    filtered_to_scheduled: bool
    scheduled_candidates: int
    items: list[PredictResponseItem]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/refresh-data")
def refresh_data():
    settings = get_settings()
    try:
        data = extract_all(settings)
        out = transform_raw_to_csv(settings)
        return {
            "status": "ok",
            "processed": {k: str(v) for k, v in out.items()},
            "extract_errors": data.get("_errors", {}),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
def train():
    settings = get_settings()
    try:
        res = train_model(settings)
        return {"status": "ok", **res}
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predict", response_model=PredictResponse)
def predict(
    restaurante_id: int = Query(..., ge=1),
    top_k: int = Query(10, ge=1, le=100),
    week_start: date | None = Query(None, description="Solo informativo; si no se envía, se usa el próximo lunes"),
):
    settings = get_settings()
    if week_start is None:
        today = date.today()
        days_to_monday = (7 - today.weekday()) % 7
        if days_to_monday == 0:
            days_to_monday = 7
        week_start = today + timedelta(days=days_to_monday)

    try:
        scheduled_ids = _scheduled_plato_ids_for_week(settings, restaurante_id=restaurante_id, week_start=week_start)
        preds = predict_top_dishes(settings, restaurante_id=restaurante_id, top_k=top_k, week_start=week_start)
        return PredictResponse(
            restaurante_id=restaurante_id,
            week_start=week_start,
            top_k=top_k,
            filtered_to_scheduled=bool(scheduled_ids),
            scheduled_candidates=len(scheduled_ids),
            items=[PredictResponseItem(**p.__dict__) for p in preds],
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
