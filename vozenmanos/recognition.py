"""Predicción, suavizado de probabilidades y filtro de estabilidad.

El score de ``predict_proba`` no está calibrado: se usa como umbral operativo,
no como una promesa de exactitud. El suavizado temporal reduce el parpadeo
entre letras parecidas sin ocultar la incertidumbre del modelo.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config import DEMO_MODEL_PATH, FEATURE_COUNT, MODEL_PATH
from .features import BASE_FEATURE_COUNT, MODEL_FEATURE_COUNT, expand_features
from .letters import NEUTRAL_LABEL, is_letter

NEUTRAL = NEUTRAL_LABEL

# Valores por defecto pensados para una demo fluida: permiten confirmar la seña
# sin exigir una confianza tan alta ni una retención tan larga. Siguen siendo
# parámetros operativos, no probabilidades calibradas.
DEFAULT_THRESHOLD = 0.45
DEFAULT_DURATION = 0.40
DEFAULT_GRACE = 0.30


class ModelLoadError(RuntimeError):
    """Error legible al cargar o usar un modelo entrenado."""


def pretty_label(label: str | None) -> str:
    """Etiqueta apta para mostrar en pantalla."""
    if not label:
        return "-"
    text = str(label)
    if is_letter(text) or text == NEUTRAL_LABEL:
        return text
    return text.replace("_", " ").strip()


def load_metadata(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Lee el JSON de metadatos junto al modelo; nunca falla por él."""
    path = Path(model_path).with_suffix(".json")
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass
class PredictionState:
    candidate: str | None = None
    since: float = 0.0
    last_seen: float = 0.0
    elapsed: float = 0.0
    stable: bool = False
    accepted: str | None = None


class StabilityFilter:
    """Exige que la misma clase se mantenga para confirmar un gesto.

    - ``threshold``: score mínimo para aceptar una predicción.
    - ``duration``: segundos consecutivos para marcar el gesto como estable.
    - ``grace``: tolerancia ante pérdidas breves de mano o confianza.

    El estado de confirmación y el score son conceptos distintos; no deben
    presentarse como una probabilidad calibrada.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        duration: float = DEFAULT_DURATION,
        grace: float = DEFAULT_GRACE,
    ):
        if not 0 < threshold <= 1:
            raise ValueError("threshold debe estar entre 0 y 1")
        if duration <= 0:
            raise ValueError("duration debe ser positiva")
        if grace < 0:
            raise ValueError("grace no puede ser negativa")
        self.threshold = float(threshold)
        self.duration = float(duration)
        self.grace = float(grace)
        self.state = PredictionState()

    def reset(self) -> None:
        self.state = PredictionState()

    def update(self, label: str | None, score: float, has_hand: bool, now: float) -> PredictionState:
        state = self.state
        accepted = label if has_hand and label is not None and score >= self.threshold else None
        if accepted is not None:
            if state.candidate != accepted:
                state.candidate = accepted
                state.since = now
            state.last_seen = now
        elif state.candidate is not None and now - state.last_seen > self.grace:
            state.candidate = None
            state.since = 0.0

        state.accepted = accepted
        state.elapsed = max(0.0, now - state.since) if state.candidate else 0.0
        state.stable = bool(
            state.candidate is not None
            and accepted == state.candidate
            and state.elapsed >= self.duration
        )
        return state


class ProbabilitySmoother:
    """Promedio móvil de las probabilidades de las últimas predicciones."""

    def __init__(self, classes: list[str] | tuple[str, ...], window: int = 5):
        if window < 1:
            raise ValueError("window debe ser al menos 1")
        self.classes = [str(value) for value in classes]
        self.window = int(window)
        self.history: deque[np.ndarray] = deque(maxlen=self.window)

    def reset(self) -> None:
        self.history.clear()

    def update(self, probabilities: np.ndarray) -> np.ndarray:
        values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        if values.size != len(self.classes):
            raise ValueError(
                f"Se esperaban {len(self.classes)} probabilidades y llegaron {values.size}."
            )
        self.history.append(values)
        return np.mean(np.vstack(self.history), axis=0)


class GesturePredictor:
    """Carga un modelo local y encapsula la predicción de una muestra.

    Acepta tanto las 63 coordenadas crudas del CSV como el vector expandido de
    características. Si el modelo se entrenó con el esquema nuevo, la expansión
    se aplica automáticamente.
    """

    def __init__(self, model_path: Path = MODEL_PATH):
        self.path = Path(model_path)
        if not self.path.exists():
            raise ModelLoadError(
                f"No existe el modelo {self.path}. Entrena primero con: python 03_entrenar.py"
            )
        try:
            self.model = joblib.load(self.path)
        except Exception as exc:  # joblib puede fallar por versión o archivo corrupto
            raise ModelLoadError(f"No se pudo cargar {self.path}: {exc}") from exc
        # La inferencia es de una sola muestra: paralelizar abre un pool de
        # procesos en cada predicción (decenas de ms) y hunde los FPS del vídeo.
        # El resultado es idéntico con un solo hilo y se evita ese costo.
        if hasattr(self.model, "set_params"):
            try:
                self.model.set_params(n_jobs=1)
            except (ValueError, TypeError):
                pass
        if not hasattr(self.model, "predict_proba"):
            raise ModelLoadError("El modelo no expone predict_proba; vuelve a entrenarlo con 03_entrenar.py")
        self.metadata = load_metadata(self.path)
        classes = getattr(self.model, "classes_", None)
        if classes is None:
            classes = self.metadata.get("clases", [])
        self.classes = [str(value) for value in classes]
        if not self.classes:
            raise ModelLoadError("El modelo no contiene clases reconocibles.")
        declared = self.metadata.get("n_features") or getattr(self.model, "n_features_in_", None)
        self.n_features = int(declared or FEATURE_COUNT)
        if self.n_features < BASE_FEATURE_COUNT:
            raise ModelLoadError(
                f"El modelo declara {self.n_features} características; el mínimo es {BASE_FEATURE_COUNT}."
            )
        self.expands_features = self.n_features > BASE_FEATURE_COUNT
        self.feature_schema = self.metadata.get("esquema_features", {})

    def _model_input(self, vector: np.ndarray) -> np.ndarray:
        values = np.asarray(vector, dtype=np.float32).reshape(-1)
        if values.size == self.n_features:
            return values.reshape(1, -1)
        if values.size == BASE_FEATURE_COUNT and self.expands_features:
            return expand_features(values).reshape(1, -1)
        raise ValueError(
            f"El modelo espera {self.n_features} características y llegaron {values.size}. "
            f"Pasa {BASE_FEATURE_COUNT} coordenadas crudas o el vector expandido."
        )

    def predict(self, vector: np.ndarray) -> tuple[str, float, np.ndarray]:
        """Devuelve (etiqueta, score, probabilidades) para una muestra."""
        probs = np.asarray(self.model.predict_proba(self._model_input(vector)))[0]
        index = int(np.argmax(probs))
        return self.classes[index], float(probs[index]), probs

    @property
    def evaluation_kind(self) -> str:
        evaluation = str(self.metadata.get("evaluacion", "")).lower()
        if "leave_one_group_out" in evaluation:
            return "LOSO"
        if "group_shuffle" in evaluation or "grouped_by" in evaluation:
            return "holdout"
        return "interno"

    @property
    def accuracy(self) -> float | None:
        for key in ("exactitud_agregada", "exactitud_media", "exactitud_holdout"):
            value = self.metadata.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return None

    @property
    def feature_label(self) -> str:
        if self.expands_features:
            return f"esquema v2 ({self.n_features} car.)"
        return f"esquema v1 ({self.n_features} car.)"

    @property
    def short_summary(self) -> str:
        """Resumen ASCII, seguro para dibujar con OpenCV."""
        name = str(self.metadata.get("modelo") or type(self.model).__name__)
        accuracy = self.accuracy
        if accuracy is None:
            return f"{name} | {len(self.classes)} clases | {self.feature_label}"
        return (
            f"{name} | {self.evaluation_kind} {accuracy:.2f} | "
            f"{len(self.classes)} clases | {self.feature_label}"
        )

    @property
    def detail_summary(self) -> str:
        return f"{self.short_summary} · modelo local: {self.path.name}"


def model_has_letters(path: Path = MODEL_PATH) -> bool:
    """Indica si un modelo contiene al menos una letra del abecedario.

    Primero revisa los metadatos para evitar cargar el binario. Si no hay
    metadatos, intenta cargar el modelo; cualquier fallo se trata como "no".
    """
    path = Path(path)
    metadata = load_metadata(path)
    classes = metadata.get("clases")
    if isinstance(classes, list) and classes:
        return any(is_letter(str(label)) for label in classes)
    try:
        predictor = GesturePredictor(path)
    except (ModelLoadError, ValueError):
        return False
    return any(is_letter(label) for label in predictor.classes)


def default_model_path(
    primary: Path = MODEL_PATH,
    demo: Path = DEMO_MODEL_PATH,
) -> tuple[Path, bool]:
    """Elige el modelo para jugar. Devuelve ``(ruta, usa_demo)``.

    Usa el modelo principal si ya contiene letras; si no, cae en el modelo de
    demo A/D/NEUTRO. Si ninguno sirve, devuelve la ruta principal para que el
    mensaje de error explique cómo entrenar.
    """
    primary = Path(primary)
    demo = Path(demo)
    if model_has_letters(primary):
        return primary, False
    if demo.exists() and model_has_letters(demo):
        return demo, True
    return primary, False


class SmoothedPredictor:
    """Envuelve un predictor y suaviza las probabilidades entre fotogramas."""

    def __init__(self, predictor: GesturePredictor, window: int = 5):
        self.predictor = predictor
        self.smoother = ProbabilitySmoother(predictor.classes, window=window)

    def reset(self) -> None:
        self.smoother.reset()

    def predict(self, vector: np.ndarray) -> tuple[str, float, np.ndarray]:
        label, _score, probabilities = self.predictor.predict(vector)
        smoothed = self.smoother.update(probabilities)
        index = int(np.argmax(smoothed))
        return self.predictor.classes[index], float(smoothed[index]), smoothed

    @property
    def classes(self) -> list[str]:
        return self.predictor.classes

    @property
    def short_summary(self) -> str:
        return self.predictor.short_summary


# Compatibilidad con imports antiguos.
__all__ = [
    "DEFAULT_DURATION",
    "DEFAULT_GRACE",
    "DEFAULT_THRESHOLD",
    "GesturePredictor",
    "MODEL_FEATURE_COUNT",
    "ModelLoadError",
    "PredictionState",
    "ProbabilitySmoother",
    "SmoothedPredictor",
    "StabilityFilter",
    "default_model_path",
    "load_metadata",
    "model_has_letters",
    "pretty_label",
]
