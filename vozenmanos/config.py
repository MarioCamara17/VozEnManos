"""Rutas y constantes compartidas por todo el proyecto.

Mantener aquí una única fuente de verdad evita que los scripts usen rutas
distintas según desde dónde se ejecuten.
"""
from __future__ import annotations

from pathlib import Path

from .letters import ALL_LETTERS, NEUTRAL_LABEL, VALID_LABELS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
REFERENCE_DIR = DATA_DIR / "referencia"

TASK_PATH = MODELS_DIR / "hand_landmarker.task"
# Dataset nuevo del abecedario. El archivo anterior (muestras.csv) se conserva
# para poder migrarlo con `python -m vozenmanos migrar`.
DATA_PATH = DATA_DIR / "abecedario.csv"
LEGACY_DATA_PATH = DATA_DIR / "muestras.csv"
DEMO_DATA_PATH = DATA_DIR / "demo" / "abecedario_demo.csv"
MODEL_PATH = MODELS_DIR / "clasificador.joblib"
MODEL_META_PATH = MODEL_PATH.with_suffix(".json")
DEMO_MODEL_PATH = MODELS_DIR / "clasificador_demo.joblib"
ALPHABET_IMAGE = REFERENCE_DIR / "abecedario_lsm.png"
TRANSCRIPTS_DIR = DATA_DIR / "transcripciones"

# Una muestra se compone de tres metadatos y 63 coordenadas normalizadas.
META_COLS = ["etiqueta", "persona", "sesion"]
COLS = [f"p{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
FEATURE_COUNT = len(COLS)
FEATURE_SCHEMA_VERSION = 2

__all__ = [
    "ALPHABET_IMAGE",
    "ALL_LETTERS",
    "COLS",
    "DATA_DIR",
    "DATA_PATH",
    "DEMO_DATA_PATH",
    "DEMO_MODEL_PATH",
    "DOCS_DIR",
    "FEATURE_COUNT",
    "FEATURE_SCHEMA_VERSION",
    "LEGACY_DATA_PATH",
    "META_COLS",
    "MODELS_DIR",
    "MODEL_META_PATH",
    "MODEL_PATH",
    "NEUTRAL_LABEL",
    "REFERENCE_DIR",
    "ROOT",
    "TASK_PATH",
    "TRANSCRIPTS_DIR",
    "VALID_LABELS",
]
