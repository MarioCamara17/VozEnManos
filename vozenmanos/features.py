"""Características geométricas para reconocer letras del abecedario.

El dataset guarda 63 coordenadas normalizadas (21 puntos × xyz). El modelo no
usa solo esas coordenadas: en entrenamiento e inferencia se añaden medidas
interpretables de la forma de la mano (extensión de dedos, ángulos, distancias
entre puntas y altura de las puntas). Así el clasificador distingue mejor
letras que comparten una pose parecida.

Estas características se calculan siempre desde las 63 coordenadas, de modo que
el CSV sigue siendo compatible y no se duplican datos.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

BASE_FEATURE_COUNT = 63
FEATURE_SCHEMA_VERSION = 2

# (nombre, articulaciones de la cadena, articulación base para la escala)
FINGERS: tuple[tuple[str, tuple[int, int, int, int], int], ...] = (
    ("thumb", (1, 2, 3, 4), 2),
    ("index", (5, 6, 7, 8), 5),
    ("middle", (9, 10, 11, 12), 9),
    ("ring", (13, 14, 15, 16), 13),
    ("pinky", (17, 18, 19, 20), 17),
)
TIP_INDICES = tuple(joints[3] for _name, joints, _base in FINGERS)
WRIST = 0


def _safe_norm(vector: np.ndarray) -> float:
    value = float(np.linalg.norm(vector))
    return value if np.isfinite(value) and value > 1e-8 else 0.0


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ángulo en ``b`` normalizado a [0, 1]; 0 si la geometría es degenerada."""
    u = a - b
    v = c - b
    nu = _safe_norm(u)
    nv = _safe_norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    cosine = float(np.dot(u, v) / (nu * nv))
    cosine = max(-1.0, min(1.0, cosine))
    return float(np.arccos(cosine) / np.pi)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    value = _safe_norm(a - b)
    return value


def _finger_features(points: np.ndarray) -> tuple[list[float], list[str]]:
    wrist = points[WRIST]
    palm_center = points[[0, 5, 9, 13, 17]].mean(axis=0)
    values: list[float] = []
    names: list[str] = []

    for finger, joints, base in FINGERS:
        cmc, mcp, pip, tip = (points[index] for index in joints)
        tip_distance = _distance(tip, wrist)
        base_distance = _distance(points[base], wrist)
        extension = tip_distance / base_distance if base_distance > 1e-8 else 0.0
        values.extend(
            [
                extension,
                _angle(cmc, mcp, pip),
                _angle(mcp, pip, tip),
                _distance(tip, palm_center),
                float(tip[1] - wrist[1]),
            ]
        )
        names.extend(
            [
                f"{finger}_extension",
                f"{finger}_mcp_angle",
                f"{finger}_pip_angle",
                f"{finger}_tip_palm",
                f"{finger}_tip_y",
            ]
        )

    for first in range(len(TIP_INDICES)):
        for second in range(first + 1, len(TIP_INDICES)):
            values.append(_distance(points[TIP_INDICES[first]], points[TIP_INDICES[second]]))
            names.append(f"tip{first}_tip{second}")
    return values, names


_, FEATURE_NAMES = _finger_features(np.zeros((21, 3), dtype=np.float32))
MODEL_FEATURE_COUNT = BASE_FEATURE_COUNT + len(FEATURE_NAMES)


def expand_features(raw: Iterable[float] | np.ndarray) -> np.ndarray:
    """Convierte 63 coordenadas en el vector completo que consume el modelo."""
    vector = np.asarray(list(raw) if not isinstance(raw, np.ndarray) else raw, dtype=np.float32).reshape(-1)
    if vector.size != BASE_FEATURE_COUNT:
        raise ValueError(
            f"Se esperaban {BASE_FEATURE_COUNT} coordenadas y llegaron {vector.size}."
        )
    if not np.isfinite(vector).all():
        raise ValueError("Las coordenadas contienen valores no finitos.")
    points = vector.reshape(21, 3)[:, :2]
    engineered, _names = _finger_features(points)
    expanded = np.concatenate([vector, np.asarray(engineered, dtype=np.float32)])
    if expanded.size != MODEL_FEATURE_COUNT:
        raise RuntimeError(
            f"El vector expandido tiene {expanded.size} valores; se esperaban {MODEL_FEATURE_COUNT}."
        )
    if not np.isfinite(expanded).all():
        raise ValueError("Las características expandidas contienen valores no finitos.")
    return expanded


def expand_features_matrix(matrix: Iterable[Iterable[float]] | np.ndarray) -> np.ndarray:
    """Expande una matriz (n, 63) conservando el orden de las filas."""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != BASE_FEATURE_COUNT:
        raise ValueError(
            f"Se esperaba una matriz (n, {BASE_FEATURE_COUNT}) y llegó {array.shape}."
        )
    return np.vstack([expand_features(row) for row in array])


def describe_schema() -> dict[str, int | str]:
    """Resumen auditable del esquema para los metadatos del modelo."""
    return {
        "version": FEATURE_SCHEMA_VERSION,
        "base": BASE_FEATURE_COUNT,
        "total": MODEL_FEATURE_COUNT,
        "descripcion": (
            "63 coordenadas normalizadas + extensión/ángulos/distancia de dedos "
            "+ distancias entre puntas"
        ),
    }
