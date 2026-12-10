"""Lectura, validación, escritura y migración del dataset de landmarks."""
from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import COLS, DATA_PATH, FEATURE_COUNT, META_COLS
from .letters import (
    ALL_LETTERS,
    DYNAMIC_LETTERS,
    NEUTRAL_LABEL,
    VALID_LABELS,
    normalize_label,
)

EXPECTED_COLUMNS = META_COLS + COLS


class DatasetError(ValueError):
    """Error legible de formato o contenido del dataset."""


def validate_identifier(value: str, name: str) -> str:
    """Valida etiqueta/persona/sesión para que el CSV siga siendo simple."""
    text = str(value).strip()
    if not text:
        raise DatasetError(f"{name} no puede estar vacío.")
    if any(ch in text for ch in (",", "\n", "\r")):
        raise DatasetError(f"{name} no puede contener comas ni saltos de línea.")
    return text


def validate_label(value: str, allow_unknown: bool = False) -> str:
    """Normaliza y valida una etiqueta del abecedario."""
    text = normalize_label(value)
    if not text:
        raise DatasetError("La etiqueta no puede estar vacía.")
    if not allow_unknown and text not in VALID_LABELS:
        raise DatasetError(
            f"Etiqueta no válida: {value!r}. Usa A-Z o {NEUTRAL_LABEL}."
        )
    return text


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Carga el CSV y comprueba columnas, valores vacíos y números finitos."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            "No existe el dataset. Recolecta letras primero con 02_recolectar.py "
            "o abre la demo con: python -m vozenmanos demo"
        )
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:
        raise DatasetError(f"No se pudo leer {path}: {exc}") from exc

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise DatasetError(
            "Faltan columnas en el dataset: " + ", ".join(missing)
            + ". Revisa que el encabezado sea el esperado."
        )
    if df.empty:
        raise DatasetError("El dataset está vacío.")

    critical = df[EXPECTED_COLUMNS]
    if critical.isna().any().any():
        raise DatasetError("Hay valores vacíos en el dataset. Revisa las filas incompletas.")

    for col in META_COLS:
        df[col] = df[col].astype(str)
        if (df[col].str.strip() == "").any():
            raise DatasetError(f"Hay valores vacíos en la columna {col}.")

    try:
        values = df[COLS].to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise DatasetError("Las columnas de coordenadas deben ser numéricas.") from exc
    if not np.isfinite(values).all():
        raise DatasetError("El dataset contiene coordenadas no finitas.")
    return df


def letter_progress(df: pd.DataFrame) -> dict[str, int]:
    """Cuenta muestras por letra, incluyendo letras con cero muestras."""
    counts = df["etiqueta"].map(normalize_label).value_counts().to_dict()
    return {letter: int(counts.get(letter, 0)) for letter in ALL_LETTERS}


@dataclass(frozen=True)
class DatasetSummary:
    total: int
    by_class: dict[str, int]
    people: list[str]
    sessions: list[str]
    groups: int
    sessions_by_class: dict[str, int]
    letters: dict[str, int] = field(default_factory=dict)
    missing_letters: list[str] = field(default_factory=list)
    legacy_labels: list[str] = field(default_factory=list)

    def warnings(self) -> list[str]:
        alerts: list[str] = []
        if len(self.people) < 2:
            alerts.append(
                "Solo hay una persona en el dataset; la evaluación no demuestra "
                "generalización a otras personas."
            )
        if len(self.by_class) < 2:
            alerts.append("Se necesitan al menos dos clases, incluyendo NEUTRO.")

        if self.legacy_labels:
            alerts.append(
                "Hay etiquetas fuera del abecedario que se excluirán al entrenar: "
                + ", ".join(self.legacy_labels)
                + ". Migra o elimina esas filas si quieres usarlas."
            )

        if not any(self.letters.values()):
            alerts.append("Todavía no hay letras del abecedario en el dataset.")
        elif self.missing_letters:
            shown = ", ".join(self.missing_letters[:14])
            extra = "" if len(self.missing_letters) <= 14 else f" y {len(self.missing_letters) - 14} más"
            alerts.append(f"Faltan {len(self.missing_letters)} letras: {shown}{extra}.")

        low = {label: count for label, count in self.letters.items() if 0 < count < 30}
        if low:
            detail = ", ".join(f"{label}={count}" for label, count in low.items())
            alerts.append(f"Letras con menos de 30 muestras: {detail}.")

        single_session = {
            label: self.sessions_by_class.get(label, 0)
            for label in self.letters
            if 0 < self.letters[label] and self.sessions_by_class.get(label, 0) < 2
        }
        if single_session:
            detail = ", ".join(f"{label}={count}" for label, count in single_session.items())
            alerts.append(f"Letras presentes en una sola sesión: {detail}. Graba otra sesión.")

        if NEUTRAL_LABEL not in self.by_class:
            alerts.append("Falta la clase NEUTRO para representar la ausencia de seña.")

        dynamic_present = [label for label in DYNAMIC_LETTERS if self.letters.get(label, 0) > 0]
        if dynamic_present:
            alerts.append(
                "Letras con movimiento en la lámina ("
                + ", ".join(dynamic_present)
                + "): el modelo estático puede confundirlas con su pose final."
            )
        return alerts


def summarize(df: pd.DataFrame) -> DatasetSummary:
    labels = df["etiqueta"].map(normalize_label)
    by_class = {str(k): int(v) for k, v in labels.value_counts().sort_index().items()}
    people = sorted(df["persona"].astype(str).unique().tolist())
    sessions = sorted(df["sesion"].astype(str).unique().tolist())
    groups = df.assign(
        _grupo=df["persona"].astype(str) + "__" + df["sesion"].astype(str)
    )["_grupo"].nunique()
    sessions_by_class = {
        str(k): int(v)
        for k, v in df.assign(
            _etiqueta=labels,
            _grupo=df["persona"].astype(str) + "__" + df["sesion"].astype(str),
        ).groupby("_etiqueta")["_grupo"].nunique().items()
    }
    letters = letter_progress(df)
    missing_letters = [letter for letter, count in letters.items() if count == 0]
    legacy_labels = sorted(set(by_class) - set(VALID_LABELS))
    return DatasetSummary(
        total=int(len(df)),
        by_class=by_class,
        people=people,
        sessions=sessions,
        groups=int(groups),
        sessions_by_class=sessions_by_class,
        letters=letters,
        missing_letters=missing_letters,
        legacy_labels=legacy_labels,
    )


class SampleWriter:
    """Escribe muestras de forma incremental y comprueba el encabezado existente."""

    def __init__(self, path: Path = DATA_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        if not is_new:
            try:
                with self.path.open("r", newline="", encoding="utf-8-sig") as existing:
                    header = next(csv.reader(existing), [])
            except OSError as exc:
                raise DatasetError(f"No se pudo leer el encabezado de {self.path}: {exc}") from exc
            if header != EXPECTED_COLUMNS:
                raise DatasetError(
                    f"El encabezado de {self.path.name} no coincide con el formato esperado. "
                    "Haz una copia de seguridad y crea un dataset nuevo."
                )

        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(EXPECTED_COLUMNS)
            self._file.flush()
        self.saved = 0

    def add(self, label: str, person: str, session: str, vector: Iterable[float]) -> None:
        label = validate_label(label)
        person = validate_identifier(person, "persona")
        session = validate_identifier(session, "sesion")
        vec = np.asarray(list(vector), dtype=np.float32).reshape(-1)
        if vec.size != FEATURE_COUNT:
            raise DatasetError(f"La muestra debe tener {FEATURE_COUNT} valores y tiene {vec.size}.")
        if not np.isfinite(vec).all():
            raise DatasetError("La muestra contiene valores no finitos.")
        self._writer.writerow([label, person, session, *vec.astype(float).tolist()])
        self._file.flush()
        self.saved += 1

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> SampleWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def migrate_dataset(
    source: Path,
    destination: Path,
    mapping: dict[str, str],
    force: bool = False,
) -> dict[str, Any]:
    """Copia un dataset antiguo a un CSV nuevo aplicando un mapa de etiquetas.

    Las etiquetas que ya son letras se conservan. Las que no estén en el mapa y
    no sean válidas se descartan (y se informa cuántas). El destino no se
    sobrescribe salvo que ``force`` sea verdadero.
    """
    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        raise DatasetError("El origen y el destino no pueden ser el mismo archivo.")
    if destination.exists() and not force:
        raise DatasetError(
            f"El destino ya existe: {destination}. Usa --forzar para sobrescribirlo."
        )

    normalized_map = {
        normalize_label(old): validate_label(new)
        for old, new in mapping.items()
    }
    df = load_dataset(source)
    counts: dict[str, int] = {}
    skipped: dict[str, int] = {}
    written = 0

    if destination.exists() and force:
        destination.unlink()

    with SampleWriter(destination) as writer:
        for _, row in df.iterrows():
            old = normalize_label(row["etiqueta"])
            new = normalized_map.get(old, old if old in VALID_LABELS else None)
            if new is None:
                skipped[old] = skipped.get(old, 0) + 1
                continue
            writer.add(new, str(row["persona"]), str(row["sesion"]), row[COLS].to_numpy())
            counts[new] = counts.get(new, 0) + 1
            written += 1

    if written == 0:
        raise DatasetError(
            "No se escribió ninguna muestra. Revisa el mapa de etiquetas o el dataset de origen."
        )
    return {
        "origen": str(source),
        "destino": str(destination),
        "escritas": written,
        "por_clase": dict(sorted(counts.items())),
        "descartadas": dict(sorted(skipped.items())),
    }
