from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class ApiError(Exception):
    message: str
    status_code: int | None = None

    def __str__(self) -> str:  # pragma: no cover
        if self.status_code is None:
            return self.message
        return f"{self.message} (status={self.status_code})"


class MenuApiClient:
    def __init__(self, base_url: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.session = requests.Session()

    def get_json(self, path: str) -> Any:
        url = f"{self.base_url}{path}"
        resp = self.session.get(url, timeout=self.timeout_s)
        if resp.status_code >= 400:
            raise ApiError(f"GET {path} failed", status_code=resp.status_code)
        return resp.json()

    def fetch_all(self) -> dict[str, Any]:
        paths = {
            "platos": "/api/platos",
            "restaurantes": "/api/restaurantes",
            "usuarios": "/api/usuarios",
            "valoraciones": "/api/valoraciones",
            "menus_diarios": "/api/menus-diarios",
            "menu_platos": "/api/menu-platos",
        }

        data: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for key, path in paths.items():
            try:
                data[key] = self.get_json(path)
            except ApiError as e:
                # Continuar con extracción parcial
                errors[key] = str(e)
                data[key] = []

        if errors:
            data["_errors"] = errors

        return data
