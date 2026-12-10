"""Descarga atómica del modelo oficial Hand Landmarker de MediaPipe."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlretrieve

from .config import TASK_PATH

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MIN_SIZE = 1_000_000


def _progress(blocks: int, block_size: int, total: int) -> None:
    if total <= 0:
        return
    percent = min(100, int(blocks * block_size * 100 / total))
    print(f"\rDescargando modelo... {percent:3d}%", end="", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Descarga el modelo oficial de manos.")
    parser.add_argument("--forzar", action="store_true", help="Volver a descargar aunque exista")
    parser.add_argument("--salida", type=Path, default=TASK_PATH)
    args = parser.parse_args(argv)

    destination = Path(args.salida)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size >= MIN_SIZE and not args.forzar:
        print(f"Ya existe el modelo: {destination}")
        return 0

    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        print("Descargando desde Google MediaPipe...")
        urlretrieve(TASK_URL, temporary, reporthook=_progress)
        print()
        if temporary.stat().st_size < MIN_SIZE:
            raise RuntimeError("El archivo descargado es demasiado pequeño; puede estar incompleto.")
        temporary.replace(destination)
    except Exception as exc:
        print(f"\nError al descargar el modelo: {exc}")
        print("Comprueba tu conexión a Internet y vuelve a intentarlo.")
        if temporary.exists():
            temporary.unlink(missing_ok=True)
        return 1

    print(f"Modelo descargado ({destination.stat().st_size:,} bytes): {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
