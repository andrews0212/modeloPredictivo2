from __future__ import annotations

import argparse
import json
from datetime import date

from .config import get_settings
from .extract import extract_all
from .demo_data import seed_demo_processed
from .transform import transform_raw_to_csv
from .train import train_model
from .predict import predict_top_dishes


def main() -> None:
    parser = argparse.ArgumentParser(prog="menupredictor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("extract", help="Descarga JSON desde los endpoints y guarda en data/raw")
    sub.add_parser("transform", help="Convierte data/raw/*.json a CSV en data/processed")
    sub.add_parser("train", help="Entrena el modelo y lo guarda en data/models")
    sub.add_parser("seed-demo", help="Genera CSVs de ejemplo en data/processed (para pruebas)")

    p_pred = sub.add_parser("predict", help="Imprime top platos recomendados")
    p_pred.add_argument("--restaurante-id", type=int, required=True)
    p_pred.add_argument("--top-k", type=int, default=None)
    p_pred.add_argument("--week-start", type=str, default=None, help="YYYY-MM-DD (filtra a platos en menús de esa semana)")

    args = parser.parse_args()
    settings = get_settings()

    if args.cmd == "extract":
        extract_all(settings)
        print("ok")
        return

    if args.cmd == "seed-demo":
        out = seed_demo_processed(settings)
        print(json.dumps({k: str(v) for k, v in out.items()}, indent=2, ensure_ascii=False))
        return

    if args.cmd == "transform":
        out = transform_raw_to_csv(settings)
        print(json.dumps({k: str(v) for k, v in out.items()}, indent=2, ensure_ascii=False))
        return

    if args.cmd == "train":
        res = train_model(settings)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.cmd == "predict":
        week_start: date | None = None
        if args.week_start:
            week_start = date.fromisoformat(args.week_start)
        preds = predict_top_dishes(settings, restaurante_id=args.restaurante_id, top_k=args.top_k, week_start=week_start)
        print(json.dumps([p.__dict__ for p in preds], indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
