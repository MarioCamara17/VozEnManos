"""Abre el juego de deletreo con el mejor modelo disponible.

Uso:
    python 06_jugar.py
    python 06_jugar.py --practicar
    python 06_jugar.py --modelo models/clasificador_demo.joblib
    python 06_jugar.py --camara 1 --umbral 0.45 --estabilidad 0.40

Si el modelo principal no contiene letras del abecedario y existe el modelo de
demo (A/D/NEUTRO), se usa la demo automáticamente para que puedas probar el
juego sin recolectar todo el abecedario.
"""
from __future__ import annotations

import sys

from vozenmanos.app import main as app_main
from vozenmanos.recognition import default_model_path


def _resolve_argv(argv: list[str]) -> list[str]:
    if any(item == "--modelo" or item.startswith("--modelo=") for item in argv):
        return argv

    model_path, used_demo = default_model_path()
    if used_demo:
        print(
            "El modelo principal todavía no contiene letras del abecedario. "
            f"Se usará la demo: {model_path.name}"
        )
        return ["--modelo", str(model_path), *argv]

    if not model_path.exists():
        print(
            "Aún no hay modelo. Prepara la demo con: python -m vozenmanos demo "
            "o recolecta letras y ejecuta python 03_entrenar.py"
        )
    return argv


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    return app_main(_resolve_argv(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
