from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
import os


@dataclass(frozen=True)
class Settings:
    api_base_url: str
    data_dir: Path
    request_timeout_s: float = 30.0
    bayes_m: float = 5.0
    top_k_default: int = 10

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


def get_settings() -> Settings:
    load_dotenv(override=False)

    api_base_url = os.getenv("MENURESTAURANTE_API_BASE_URL", "http://localhost:8080").rstrip("/")
    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    bayes_m = float(os.getenv("BAYES_M", "5"))
    top_k_default = int(os.getenv("TOP_K_DEFAULT", "10"))

    return Settings(
        api_base_url=api_base_url,
        data_dir=data_dir,
        bayes_m=bayes_m,
        top_k_default=top_k_default,
    )
