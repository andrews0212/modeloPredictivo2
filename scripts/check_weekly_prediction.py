from __future__ import annotations

import argparse

import pandas as pd
import requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--restaurante-id", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    platos = pd.read_csv("data/processed/platos.csv")
    vals = pd.read_csv("data/processed/valoraciones.csv")

    vals["puntuacion"] = pd.to_numeric(vals.get("puntuacion"), errors="coerce")
    vals = vals.dropna(subset=["idPlato", "idRestaurante", "puntuacion"])

    api = requests.get(
        f"{args.api.rstrip('/')}/predict",
        params={"restaurante_id": args.restaurante_id, "top_k": args.top_k},
        timeout=10,
    )
    api.raise_for_status()
    payload = api.json()

    print(f"API week_start: {payload.get('week_start')}")
    print("\nAPI /predict top:")
    for it in payload.get("items", []):
        print(
            f"- {it['idPlato']:>3} | {it['nombre']:<30} | score={it['score']:.3f} | "
            f"n_pair={it['n_valoraciones']} | mean_pair={it['mean_puntuacion']}"
        )

    vrest = vals[vals["idRestaurante"] == args.restaurante_id]
    if vrest.empty:
        print(f"\nNo hay valoraciones para restaurante {args.restaurante_id}; no se puede comparar con top real.")
        return

    agg = (
        vrest.groupby("idPlato", as_index=False)
        .agg(n=("puntuacion", "size"), mean=("puntuacion", "mean"))
        .sort_values(["mean", "n"], ascending=[False, False])
    )
    agg = agg.merge(
        platos.rename(columns={"id": "idPlato", "nombre": "nombre_plato"})[["idPlato", "nombre_plato"]],
        on="idPlato",
        how="left",
    )

    print("\nTOP real (restaurante) por media de puntuación:")
    print(agg.head(args.top_k).to_string(index=False))

    api_ids = {int(it["idPlato"]) for it in payload.get("items", [])}
    real_ids = set(agg.head(args.top_k)["idPlato"].astype(int).tolist())
    print("\nIntersección API vs TOP real:", sorted(api_ids & real_ids))


if __name__ == "__main__":
    main()
