"""Demo rápida para ver el juego sin recolectar todo el abecedario.

Si ya existe un dataset con letras, entrena la demo con él. Si no, migra las
muestras antiguas (PUNO_CERRADO → A, INDICE_ARRIBA → D) a un dataset de demo
separado. El modelo resultante solo reconoce esas letras y NEUTRO; se guarda en
``models/clasificador_demo.joblib`` para no confundirlo con el modelo completo.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .config import DATA_PATH, DEMO_DATA_PATH, DEMO_MODEL_PATH, LEGACY_DATA_PATH
from .dataset import DatasetError, load_dataset, migrate_dataset, summarize
from .training import TrainingError, train

LEGACY_MAPPING = {
    "PUNO_CERRADO": "A",
    "INDICE_ARRIBA": "D",
}


def _has_letters(path: Path) -> bool:
    try:
        summary = summarize(load_dataset(path))
    except Exception:
        return False
    return sum(1 for count in summary.letters.values() if count > 0) >= 2


def _needs_update(source: Path, destination: Path) -> bool:
    if not destination.exists():
        return True
    try:
        return source.stat().st_mtime > destination.stat().st_mtime
    except OSError:
        return True


def prepare_demo(retrain: bool = False) -> tuple[Path, str]:
    """Prepara datos y modelo de demo. Devuelve (ruta_modelo, descripción)."""
    source: Path
    mapping: dict[str, str]
    description: str

    if _has_letters(DATA_PATH):
        source = DATA_PATH
        mapping = {}
        description = "Demo entrenada con tu dataset actual de letras."
    elif LEGACY_DATA_PATH.exists():
        source = LEGACY_DATA_PATH
        mapping = LEGACY_MAPPING
        description = (
            "Demo inicial con A, D y NEUTRO migrados de data/muestras.csv. "
            "No es un modelo completo del abecedario."
        )
    else:
        raise DatasetError(
            "No hay datos para la demo. Recolecta letras con: "
            "python 02_recolectar.py --alfabeto --persona p01 --sesion s01"
        )

    if retrain or _needs_update(source, DEMO_DATA_PATH):
        print(f"Preparando dataset de demo desde: {source}")
        result = migrate_dataset(source, DEMO_DATA_PATH, mapping, force=True)
        print(
            f"Demo: {result['escritas']} muestras | "
            + ", ".join(f"{key}={value}" for key, value in result["por_clase"].items())
        )
        if result["descartadas"]:
            print(
                "Descartadas: "
                + ", ".join(f"{key}={value}" for key, value in result["descartadas"].items())
            )

    if retrain or _needs_update(DEMO_DATA_PATH, DEMO_MODEL_PATH):
        print("Entrenando modelo de demo...")
        train(DEMO_DATA_PATH, DEMO_MODEL_PATH, include_other=False)
    else:
        print(f"Modelo de demo ya preparado: {DEMO_MODEL_PATH}")
    return DEMO_MODEL_PATH, description


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepara una demo rápida del juego de deletreo y la abre."
    )
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--solo-preparar", action="store_true",
                        help="Entrena la demo sin abrir la interfaz")
    parser.add_argument("--reentrenar", action="store_true",
                        help="Vuelve a migrar y entrenar aunque existan archivos")
    args = parser.parse_args(argv)

    try:
        model, description = prepare_demo(retrain=args.reentrenar)
    except (DatasetError, TrainingError) as exc:
        print(f"Error: {exc}")
        return 1
    except OSError as exc:
        print(f"Error de archivo: {exc}")
        return 1

    print("\n" + description)
    print(f"Modelo de demo: {model}")
    if args.solo_preparar:
        print("Siguiente paso: python 06_jugar.py --modelo models/clasificador_demo.joblib")
        return 0

    from .app import main as app_main

    return app_main(["--modelo", str(model), "--camara", str(args.camara)])


if __name__ == "__main__":
    raise SystemExit(main())
