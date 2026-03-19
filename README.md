# MenuPredictor (extract → CSV → train → API)

Esta app hace:

1) Extrae datos desde tu backend Spring Boot (endpoints `/api/...`).
2) Normaliza y genera CSV en `data/processed/`.
3) Entrena un modelo que estima la puntuación esperada por plato (por restaurante) usando valoraciones históricas.
4) Expone una API en FastAPI para pedir recomendaciones (top platos) para la próxima semana.

> Nota: en los DTO actuales **no existe fecha de valoración**, así que la predicción semanal se interpreta como “top platos esperados” (no una serie temporal real por semana).

## Configuración

Crea un `.env` (puedes copiar `.env.example`) y ajusta:

- `MENURESTAURANTE_API_BASE_URL` (ej: `http://localhost:8080`)

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

```bash
python -m app.cli extract
python -m app.cli transform
python -m app.cli train
python -m app.cli predict --restaurante-id 1 --top-k 10
```

## API (FastAPI)

```bash
uvicorn app.api:app --reload --port 8000
```

### Predicción

- `GET /predict?restaurante_id=1&top_k=10`

### Actualizar datos y entrenar

- `POST /refresh-data`
- `POST /train`
