from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Settings


def _read_raw_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _to_frame(payload: Any) -> pd.DataFrame:
    if payload is None:
        return pd.DataFrame()
    if isinstance(payload, list):
        return pd.json_normalize(payload)
    return pd.json_normalize([payload])


def transform_raw_to_csv(settings: Settings) -> dict[str, Path]:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    platos = _to_frame(_read_raw_json(settings.raw_dir / "platos.json"))
    restaurantes = _to_frame(_read_raw_json(settings.raw_dir / "restaurantes.json"))
    usuarios = _to_frame(_read_raw_json(settings.raw_dir / "usuarios.json"))
    valoraciones = _to_frame(_read_raw_json(settings.raw_dir / "valoraciones.json"))
    menus_diarios = _to_frame(_read_raw_json(settings.raw_dir / "menus_diarios.json"))
    menu_platos = _to_frame(_read_raw_json(settings.raw_dir / "menu_platos.json"))

    # Si vienen listas vacías, pandas genera DataFrames sin columnas; forzar headers esperados.
    if platos.empty and len(platos.columns) == 0:
        platos = pd.DataFrame(columns=["id", "nombre", "categoria", "tipoCocina"])
    if restaurantes.empty and len(restaurantes.columns) == 0:
        restaurantes = pd.DataFrame(
            columns=["id", "nombre", "direccion", "latitud", "longitud", "capacidadMaxima", "idUsuario"]
        )
    if usuarios.empty and len(usuarios.columns) == 0:
        usuarios = pd.DataFrame(columns=["id", "nombre", "email", "empresa", "contraseña", "esEmpleado", "idRestaurante"])
    if valoraciones.empty and len(valoraciones.columns) == 0:
        valoraciones = pd.DataFrame(
            columns=["id", "idUsuario", "idRestaurante", "idPlato", "puntuacion", "comentario"]
        )
    if menus_diarios.empty and len(menus_diarios.columns) == 0:
        menus_diarios = pd.DataFrame(columns=["id", "fecha", "idRestaurante", "urlImagen", "platos", "precioMenu"])
    if menu_platos.empty and len(menu_platos.columns) == 0:
        menu_platos = pd.DataFrame(columns=["id", "idMenuDiario", "idPlato"])

    # Normalizaciones específicas
    if "fecha" in menus_diarios.columns:
        menus_diarios["fecha"] = pd.to_datetime(menus_diarios["fecha"], errors="coerce").dt.date

    # MenuDiarioDTO trae idRestaurante como objeto; extraer id si aplica.
    if "idRestaurante.id" in menus_diarios.columns and "idRestaurante" not in menus_diarios.columns:
        menus_diarios = menus_diarios.rename(columns={"idRestaurante.id": "idRestaurante"})

    menu_diario_platos = pd.DataFrame(columns=["idMenuDiario", "idPlato"])
    if "platos" in menus_diarios.columns:
        rows: list[dict[str, Any]] = []
        for _, r in menus_diarios[["id", "platos"]].iterrows():
            menu_id = r.get("id")
            platos_list = r.get("platos")
            if not isinstance(platos_list, list):
                continue
            for plato in platos_list:
                if isinstance(plato, dict) and "id" in plato:
                    rows.append({"idMenuDiario": menu_id, "idPlato": plato["id"]})
        if rows:
            menu_diario_platos = pd.DataFrame(rows)

    # Guardar CSVs
    out: dict[str, Path] = {}

    def save(df: pd.DataFrame, name: str) -> None:
        path = settings.processed_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        out[name] = path

    save(platos, "platos")
    save(restaurantes, "restaurantes")
    save(usuarios, "usuarios")
    save(valoraciones, "valoraciones")
    save(menus_diarios.drop(columns=["platos"], errors="ignore"), "menus_diarios")
    save(menu_platos, "menu_platos")
    save(menu_diario_platos, "menu_diario_platos")

    return out
