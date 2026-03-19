from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Settings


def seed_demo_processed(settings: Settings) -> dict[str, Path]:
    """Genera CSVs mínimos de ejemplo en data/processed/.

    Útil para validar el pipeline cuando el backend aún no tiene registros.
    """

    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    platos = pd.DataFrame(
        [
            {"id": 1, "nombre": "Paella", "categoria": "Principal", "tipoCocina": "Española"},
            {"id": 2, "nombre": "Tacos al pastor", "categoria": "Principal", "tipoCocina": "Mexicana"},
            {"id": 3, "nombre": "Ensalada César", "categoria": "Entrante", "tipoCocina": "Internacional"},
            {"id": 4, "nombre": "Sushi mixto", "categoria": "Principal", "tipoCocina": "Japonesa"},
            {"id": 5, "nombre": "Tarta de queso", "categoria": "Postre", "tipoCocina": "Internacional"},
        ]
    )

    valoraciones = pd.DataFrame(
        [
            {"id": 1, "idUsuario": 1, "idRestaurante": 1, "idPlato": 1, "puntuacion": 5, "comentario": "Excelente"},
            {"id": 2, "idUsuario": 2, "idRestaurante": 1, "idPlato": 1, "puntuacion": 4, "comentario": "Muy buena"},
            {"id": 3, "idUsuario": 1, "idRestaurante": 1, "idPlato": 2, "puntuacion": 4, "comentario": "Rico"},
            {"id": 4, "idUsuario": 3, "idRestaurante": 1, "idPlato": 3, "puntuacion": 3, "comentario": "Ok"},
            {"id": 5, "idUsuario": 2, "idRestaurante": 1, "idPlato": 5, "puntuacion": 5, "comentario": "Top"},
            {"id": 6, "idUsuario": 4, "idRestaurante": 2, "idPlato": 4, "puntuacion": 5, "comentario": "Perfecto"},
            {"id": 7, "idUsuario": 5, "idRestaurante": 2, "idPlato": 4, "puntuacion": 4, "comentario": "Muy bueno"},
            {"id": 8, "idUsuario": 4, "idRestaurante": 2, "idPlato": 2, "puntuacion": 3, "comentario": "Bien"},
            {"id": 9, "idUsuario": 6, "idRestaurante": 2, "idPlato": 1, "puntuacion": 4, "comentario": "Bien"},
            {"id": 10, "idUsuario": 7, "idRestaurante": 2, "idPlato": 5, "puntuacion": 5, "comentario": "Genial"},
        ]
    )

    # Otros CSVs (opcionales): se dejan con headers esperados
    restaurantes = pd.DataFrame(
        [
            {"id": 1, "nombre": "Restaurante A", "direccion": "Calle 1", "latitud": 0.0, "longitud": 0.0, "capacidadMaxima": 50, "idUsuario": 1},
            {"id": 2, "nombre": "Restaurante B", "direccion": "Calle 2", "latitud": 0.0, "longitud": 0.0, "capacidadMaxima": 80, "idUsuario": 2},
        ]
    )

    usuarios = pd.DataFrame(
        [
            {"id": 1, "nombre": "Ana", "email": "ana@example.com", "empresa": "X", "contraseña": "", "esEmpleado": False, "idRestaurante": None},
            {"id": 2, "nombre": "Luis", "email": "luis@example.com", "empresa": "X", "contraseña": "", "esEmpleado": False, "idRestaurante": None},
        ]
    )

    menus_diarios = pd.DataFrame(columns=["id", "fecha", "idRestaurante", "urlImagen", "precioMenu"])
    menu_platos = pd.DataFrame(columns=["id", "idMenuDiario", "idPlato"])
    menu_diario_platos = pd.DataFrame(columns=["idMenuDiario", "idPlato"])

    out: dict[str, Path] = {}

    def save(df: pd.DataFrame, name: str) -> None:
        path = settings.processed_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        out[name] = path

    save(platos, "platos")
    save(valoraciones, "valoraciones")
    save(restaurantes, "restaurantes")
    save(usuarios, "usuarios")
    save(menus_diarios, "menus_diarios")
    save(menu_platos, "menu_platos")
    save(menu_diario_platos, "menu_diario_platos")

    return out
