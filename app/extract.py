from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .http_client import MenuApiClient


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_all(settings: Settings) -> dict[str, Any]:
    client = MenuApiClient(settings.api_base_url, timeout_s=settings.request_timeout_s)
    data = client.fetch_all()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for key, payload in data.items():
        _write_json(settings.raw_dir / f"{key}.json", payload)
        _write_json(settings.raw_dir / f"{key}.{stamp}.json", payload)

    return data
