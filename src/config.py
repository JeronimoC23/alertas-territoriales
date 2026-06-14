"""Configuración: variables de entorno y conexión a la base.

Etapa 1. Carga `.env` con python-dotenv y expone la conexión a Postgres/Supabase
y las rutas del repo.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Raíz del repo (alertas-territoriales/)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# Cargar variables de entorno desde .env (si existe) una sola vez.
load_dotenv(ROOT_DIR / ".env")


def get_database_url() -> str:
    """Devuelve DATABASE_URL desde el entorno (.env).

    Acepta tanto el formato `postgresql://...` como `postgresql+psycopg2://...`;
    normaliza al driver psycopg2 para SQLAlchemy.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL no está definida. Copiá .env.example a .env y completala "
            "(ver db/README.md)."
        )
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


@lru_cache(maxsize=1)
def get_engine():
    """Devuelve un Engine de SQLAlchemy conectado a Postgres/Supabase.

    Cacheado: una sola instancia por proceso. `pool_pre_ping` evita conexiones
    muertas en pools de Supabase.
    """
    from sqlalchemy import create_engine

    return create_engine(get_database_url(), pool_pre_ping=True, future=True)


def get_boletin_data_dir() -> Path:
    """Ruta a los JSON de origen del proyecto entrelin[IA]s (boletin_oficial/data)."""
    raw = os.environ.get("BOLETIN_OFICIAL_DATA_DIR", "")
    if not raw:
        raise RuntimeError(
            "BOLETIN_OFICIAL_DATA_DIR no está definida en .env (ruta a "
            "boletin_oficial/data)."
        )
    path = Path(raw).expanduser()
    # Resolver rutas relativas respecto de la raíz del repo, no del cwd.
    if not path.is_absolute():
        path = (ROOT_DIR / path).resolve()
    return path
