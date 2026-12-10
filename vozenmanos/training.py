"""Entrenamiento y comparación de modelos con evaluación agrupada.

La unidad de agrupación es ``persona__sesion``. Nunca se mezclan muestras de
la misma sesión entre entrenamiento y prueba. Se comparan RandomForest y MLP,
se elige el mejor por exactitud agregada (ponderada por muestras) y se
reentrena con todos los datos. La media se usa solo como desempate porque un
pliegue pequeño puede distorsionarla.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .config import COLS, DATA_PATH, MODEL_PATH
from .dataset import DatasetError, load_dataset, summarize
from .features import describe_schema, expand_features_matrix
from .letters import (
    ALL_LETTERS,
    DYNAMIC_LETTERS,
    NEUTRAL_LABEL,
    VALID_LABELS,
    is_letter,
    normalize_label,
    sort_letters,
)
from .recognition import DEFAULT_DURATION, DEFAULT_GRACE, DEFAULT_THRESHOLD


class TrainingError(RuntimeError):
    """No hay condiciones suficientes para entrenar/evaluar."""


@dataclass(frozen=True)
class Fold:
    group: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    missing_in_train: tuple[str, ...] = ()
    missing_in_test: tuple[str, ...] = ()


@dataclass
class EvalResult:
    name: str
    mean_accuracy: float
    std_accuracy: float
    pooled_accuracy: float
    y_true: list[str]
    y_pred: list[str]
    folds: list[dict[str, Any]]


def model_factories(seed: int = 42) -> dict[str, Callable[[], Any]]:
    """Fábricas para obtener modelos nuevos en cada pliegue."""
    return {
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=350,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "MLP": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(256, 128),
                        alpha=1e-3,
                        max_iter=2000,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _groups(df: pd.DataFrame) -> np.ndarray:
    return (df["persona"].astype(str) + "__" + df["sesion"].astype(str)).to_numpy()


def _fold_for(groups: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
              group: str) -> Fold | None:
    train_labels = set(y[train_idx])
    test_labels = set(y[test_idx])
    if len(train_labels) < 2 or not test_labels:
        return None
    return Fold(
        group=group,
        train_idx=train_idx,
        test_idx=test_idx,
        missing_in_train=tuple(sorted(set(y) - train_labels)),
        missing_in_test=tuple(sorted(set(y) - test_labels)),
    )


def build_evaluation_folds(
    df: pd.DataFrame, seed: int = 42
) -> tuple[str, list[Fold]]:
    """Construye pliegues sin fuga de sesiones.

    Prefiere dejar una sesión completa fuera (leave-one-group-out). Si no hay
    suficientes grupos, intenta un holdout agrupado. Un pliegue es válido si el
    entrenamiento conserva al menos dos clases; las clases ausentes se anotan
    en el pliegue para que la evaluación sea honesta.
    """
    y = df["etiqueta"].astype(str).to_numpy()
    groups = _groups(df)
    unique_groups = sorted(set(groups))
    folds: list[Fold] = []

    for group in unique_groups:
        test_idx = np.flatnonzero(groups == group)
        train_idx = np.flatnonzero(groups != group)
        if not len(train_idx) or not len(test_idx):
            continue
        fold = _fold_for(groups, y, train_idx, test_idx, str(group))
        if fold is not None:
            folds.append(fold)

    if len(folds) >= 2:
        return "leave_one_group_out", folds

    if len(unique_groups) < 2:
        raise TrainingError(
            "Se necesitan al menos 2 sesiones (persona__sesion) para separar "
            "entrenamiento y prueba. Recolecta otra sesión por letra."
        )

    splitter = GroupShuffleSplit(n_splits=400, test_size=0.25, random_state=seed)
    try:
        candidate_splits = splitter.split(np.zeros(len(df)), y, groups)
        for train_idx, test_idx in candidate_splits:
            if len(test_idx) < 2:
                continue
            fold = _fold_for(groups, y, train_idx, test_idx, "holdout")
            if fold is not None:
                return "group_shuffle_split", [fold]
    except ValueError as exc:
        raise TrainingError(f"No se pudo construir una partición agrupada: {exc}") from exc

    raise TrainingError(
        "No hay sesiones suficientemente variadas para evaluar todas las clases sin "
        "mezclar sesiones. Recolecta al menos 2 sesiones diferentes por letra."
    )


def _evaluate(
    name: str,
    factory: Callable[[], Any],
    folds: Sequence[Fold],
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
) -> EvalResult:
    fold_metrics: list[dict[str, Any]] = []
    y_true: list[str] = []
    y_pred: list[str] = []

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        for fold in folds:
            model = factory()
            model.fit(X[fold.train_idx], y[fold.train_idx])
            predictions = model.predict(X[fold.test_idx])
            accuracy = float(accuracy_score(y[fold.test_idx], predictions))
            fold_metrics.append(
                {
                    "grupo": fold.group,
                    "exactitud": round(accuracy, 6),
                    "n_entrenamiento": int(len(fold.train_idx)),
                    "n_prueba": int(len(fold.test_idx)),
                    "clases_ausentes_entrenamiento": list(fold.missing_in_train),
                    "clases_ausentes_prueba": list(fold.missing_in_test),
                }
            )
            y_true.extend(str(v) for v in y[fold.test_idx])
            y_pred.extend(str(v) for v in predictions)

    accuracies = [item["exactitud"] for item in fold_metrics]
    return EvalResult(
        name=name,
        mean_accuracy=float(np.mean(accuracies)),
        std_accuracy=float(np.std(accuracies)),
        pooled_accuracy=float(accuracy_score(y_true, y_pred)),
        y_true=y_true,
        y_pred=y_pred,
        folds=fold_metrics,
    )


def top_confusions(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str],
                   limit: int = 12) -> list[dict[str, Any]]:
    """Lista los pares real→predicho más frecuentes, sin contar aciertos."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    pairs: list[dict[str, Any]] = []
    for i, real in enumerate(labels):
        for j, predicted in enumerate(labels):
            if i == j:
                continue
            count = int(matrix[i, j])
            if count:
                pairs.append({"real": real, "predicho": predicted, "casos": count})
    pairs.sort(key=lambda item: (-item["casos"], item["real"], item["predicho"]))
    return pairs[:limit]


def _print_result(result: EvalResult, labels: list[str]) -> None:
    print(f"\n=== {result.name} ===")
    for fold in result.folds:
        print(
            f"  {fold['grupo']}: {fold['exactitud']:.3f} "
            f"({fold['n_prueba']} muestras de prueba)"
        )
        missing = fold.get("clases_ausentes_entrenamiento") or []
        if missing:
            print(f"    aviso: clases sin muestras de entrenamiento en este pliegue: {', '.join(missing)}")
    print(
        f"  Exactitud media: {result.mean_accuracy:.3f} ± {result.std_accuracy:.3f} "
        f"| agregada: {result.pooled_accuracy:.3f}"
    )
    print(classification_report(result.y_true, result.y_pred, labels=labels, zero_division=0))

    if len(labels) <= 12:
        print("Matriz de confusion (filas=real, columnas=predicho):", labels)
        print(confusion_matrix(result.y_true, result.y_pred, labels=labels))
    else:
        print("Confusiones mas frecuentes (real -> predicho):")
        pairs = top_confusions(result.y_true, result.y_pred, labels)
        if not pairs:
            print("  sin errores en el conjunto de prueba")
        for item in pairs:
            print(f"  {item['real']:>3} -> {item['predicho']:<3} : {item['casos']} casos")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ordered_labels(values: set[str]) -> list[str]:
    letters = sort_letters([value for value in values if is_letter(value)])
    neutral = [NEUTRAL_LABEL] if NEUTRAL_LABEL in values else []
    others = sorted(value for value in values if not is_letter(value) and value != NEUTRAL_LABEL)
    return letters + neutral + others


def train(
    dataset_path: Path = DATA_PATH,
    output_path: Path = MODEL_PATH,
    seed: int = 42,
    include_other: bool = False,
) -> dict[str, Any]:
    """Entrena, compara, guarda el mejor modelo y devuelve sus metadatos."""
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    df = load_dataset(dataset_path)
    df = df.copy()
    df["etiqueta"] = df["etiqueta"].map(normalize_label)

    excluded_counts: dict[str, int] = {}
    if not include_other:
        valid_mask = df["etiqueta"].isin(VALID_LABELS)
        if not valid_mask.all():
            excluded = df.loc[~valid_mask, "etiqueta"].value_counts().to_dict()
            excluded_counts = {str(key): int(value) for key, value in excluded.items()}
            print(
                "Aviso: se excluyen etiquetas que no son letras del abecedario: "
                + ", ".join(f"{key}={value}" for key, value in sorted(excluded_counts.items()))
                + ". Usa --incluir-otras si quieres conservarlas."
            )
        df = df.loc[valid_mask].copy()

    if df.empty:
        raise TrainingError(
            "No quedaron letras para entrenar. Recolecta muestras de A-Z o usa la demo: "
            "python -m vozenmanos demo --solo-preparar"
        )

    y = df["etiqueta"].astype(str).to_numpy()
    labels = _ordered_labels(set(y))
    if len(labels) < 2:
        raise TrainingError(
            "Se necesitan 2 o más clases, incluyendo NEUTRO. Recolecta al menos una letra."
        )

    X = expand_features_matrix(df[COLS].to_numpy(dtype=np.float32))
    summary = summarize(df)
    print(f"Dataset: {dataset_path}")
    print(f"Muestras: {summary.total} | Personas: {len(summary.people)} | "
          f"Sesiones: {len(summary.sessions)} | Grupos: {summary.groups}")
    print("Muestras por clase:", summary.by_class)
    print(f"Características del modelo: {X.shape[1]} (63 coordenadas + geometría de la mano)")
    for alert in summary.warnings():
        print(f"AVISO: {alert}")

    strategy, folds = build_evaluation_folds(df, seed=seed)
    strategy_text = (
        "leave_one_group_out_by_person_session"
        if strategy == "leave_one_group_out"
        else "group_shuffle_split_by_person_session"
    )
    print(f"Evaluación: {strategy_text} ({len(folds)} pliegue(s))")

    factories = model_factories(seed)
    results = [
        _evaluate(name, factory, folds, X, y, labels)
        for name, factory in factories.items()
    ]
    for result in results:
        _print_result(result, labels)

    # Los pliegues pueden tener tamaños muy distintos (p. ej. 17 vs 920
    # muestras). La exactitud agregada pondera por muestras; la media solo
    # desempata para evitar que un pliegue diminuto decida el ganador.
    best = max(results, key=lambda item: (item.pooled_accuracy, item.mean_accuracy))
    print(f"\nMejor modelo por exactitud agregada: {best.name}")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        final_model = factories[best.name]()
        final_model.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Comprimir mantiene el binario pequeño para compartirlo por Git/GitHub sin
    # perder compatibilidad de carga con joblib.
    joblib.dump(final_model, output_path, compress=3)

    people = sorted(df["persona"].astype(str).unique().tolist())
    sessions = sorted(df["sesion"].astype(str).unique().tolist())
    alerts = summary.warnings()
    alerts.append(
        "Holdout interno agrupado por persona y sesión; confirma el desempeño con "
        "participantes y sesiones completamente independientes."
    )
    alerts.append("Los scores de predict_proba no están necesariamente calibrados.")
    dynamic_trained = [label for label in labels if label in DYNAMIC_LETTERS]
    if dynamic_trained:
        alerts.append(
            "El modelo es estático; las letras con movimiento ("
            + ", ".join(dynamic_trained)
            + ") pueden confundirse con su pose final."
        )

    trained_letters = [label for label in labels if is_letter(label)]
    missing_letters = [letter for letter in ALL_LETTERS if letter not in set(labels)]
    metadata: dict[str, Any] = {
        "version": __version__,
        "modelo": best.name,
        "n_features": int(X.shape[1]),
        "esquema_features": describe_schema(),
        "exactitud_media": round(best.mean_accuracy, 6),
        "exactitud_std": round(best.std_accuracy, 6),
        "exactitud_agregada": round(best.pooled_accuracy, 6),
        "criterio_seleccion": "exactitud_agregada",
        # Compatibilidad con la interfaz y metadatos anteriores.
        "exactitud_holdout": round(best.mean_accuracy, 6),
        "evaluacion": strategy_text,
        "folds": best.folds,
        "matriz_confusion": confusion_matrix(best.y_true, best.y_pred, labels=labels).tolist(),
        "etiquetas_matriz": labels,
        "reporte_clasificacion": classification_report(
            best.y_true, best.y_pred, labels=labels, zero_division=0
        ),
        "confusiones_frecuentes": top_confusions(best.y_true, best.y_pred, labels, limit=20),
        "comparacion": {
            result.name: {
                "exactitud_media": round(result.mean_accuracy, 6),
                "exactitud_std": round(result.std_accuracy, 6),
                "exactitud_agregada": round(result.pooled_accuracy, 6),
                "folds": result.folds,
            }
            for result in results
        },
        "abecedario": "A-Z + NEUTRO (sin Ñ, LL, RR)",
        "umbral_por_defecto": DEFAULT_THRESHOLD,
        "estabilidad_por_defecto": DEFAULT_DURATION,
        "gracia_por_defecto": DEFAULT_GRACE,
        "clases": labels,
        "letras_entrenadas": trained_letters,
        "letras_faltantes": missing_letters,
        "letras_dinamicas": [label for label in labels if label in DYNAMIC_LETTERS],
        "etiquetas_excluidas": excluded_counts,
        "muestras_por_clase": summary.by_class,
        "muestras_totales": int(len(df)),
        "muestras_entrenamiento": int(len(df)),
        "personas": people,
        "sesiones": sessions,
        "fecha_utc": datetime.now(UTC).isoformat(),
        "huella_dataset_sha256": _sha256(dataset_path),
        "advertencia": " ".join(alerts),
        "nota": (
            "Las métricas provienen de la comparación agrupada. El modelo guardado "
            "se reentrenó después con todas las muestras disponibles."
        ),
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Modelo final guardado en: {output_path}")
    print(f"Metadatos guardados en: {metadata_path}")
    print(f"Letras entrenadas: {', '.join(trained_letters) if trained_letters else 'ninguna'}")
    if missing_letters:
        print(f"Letras pendientes: {', '.join(missing_letters)}")
    print("Siguiente paso: python 06_jugar.py  (o python 04_reconocer.py --voz)")
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa un clasificador de letras LSM estáticas."
    )
    parser.add_argument("--datos", type=Path, default=DATA_PATH, help="CSV de muestras")
    parser.add_argument("--salida", type=Path, default=MODEL_PATH, help="Ruta del modelo .joblib")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para reproducibilidad")
    parser.add_argument(
        "--incluir-otras",
        action="store_true",
        help="Incluye etiquetas que no son letras (no recomendado para el juego)",
    )
    args = parser.parse_args(argv)
    try:
        train(args.datos, args.salida, args.seed, include_other=args.incluir_otras)
    except (DatasetError, TrainingError) as exc:
        print(f"Error: {exc}")
        return 1
    except OSError as exc:
        print(f"Error de archivo: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
