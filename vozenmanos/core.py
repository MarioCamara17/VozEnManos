"""Capa de compatibilidad del núcleo original.

Los scripts antiguos importaban todo desde ``vozenmanos.core``. Esa API se
mantiene para no romper libretas o ejemplos, pero la implementación vive ahora
en módulos más pequeños (``config`` y ``vision``).
"""
from __future__ import annotations

from .config import (
    COLS,
    DATA_PATH,
    FEATURE_COUNT,
    MODEL_META_PATH,
    MODEL_PATH,
    ROOT,
    TASK_PATH,
)
from .vision import (
    CONNECTIONS,
    VideoClock,
    alphabet_strip,
    banner,
    camera,
    draw,
    features,
    landmarker,
    process_frame,
    progress_bar,
)

__all__ = [
    "COLS",
    "CONNECTIONS",
    "DATA_PATH",
    "FEATURE_COUNT",
    "MODEL_META_PATH",
    "MODEL_PATH",
    "ROOT",
    "TASK_PATH",
    "VideoClock",
    "alphabet_strip",
    "banner",
    "camera",
    "draw",
    "features",
    "landmarker",
    "process_frame",
    "progress_bar",
]
