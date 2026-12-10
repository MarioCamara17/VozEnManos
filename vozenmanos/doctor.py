"""Diagnóstico del entorno y estado del proyecto.

Las comprobaciones pesadas se importan de forma perezosa para que el comando
pueda ejecutarse incluso cuando falta una dependencia.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import __version__
from .config import DATA_PATH, LEGACY_DATA_PATH, MODEL_PATH, ROOT, TASK_PATH
from .features import MODEL_FEATURE_COUNT
from .letters import ALL_LETTERS, DYNAMIC_LETTERS, VALID_LABELS, normalize_label

OK = "OK"
WARN = "AVISO"
FAIL = "FALLA"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    @property
    def failures(self) -> int:
        return sum(1 for check in self.checks if check.status == FAIL)

    @property
    def warnings(self) -> int:
        return sum(1 for check in self.checks if check.status == WARN)


def _check_python() -> Check:
    version = sys.version_info
    text = f"{version.major}.{version.minor}.{version.micro}"
    if version < (3, 11):
        return Check(
            "Python",
            FAIL,
            f"{text} (se requiere 3.11 o superior)",
            "Instala Python 3.11 x64 y crea de nuevo el entorno virtual.",
        )
    if version >= (3, 13):
        return Check(
            "Python",
            WARN,
            f"{text} (MediaPipe puede no estar disponible)",
            "Si falla MediaPipe, usa Python 3.11 x64.",
        )
    if version[:2] != (3, 11):
        return Check("Python", WARN, f"{text} (recomendado: 3.11 x64)")
    return Check("Python", OK, text)


def _check_packages() -> list[Check]:
    required = [
        ("cv2", "opencv-contrib-python"),
        ("mediapipe", "mediapipe"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("joblib", "joblib"),
        ("customtkinter", "customtkinter"),
        ("PIL", "pillow"),
    ]
    optional = [("pyttsx3", "pyttsx3")]
    checks: list[Check] = []
    missing: list[str] = []

    for module_name, package_name in required:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "instalado")
            checks.append(Check(f"Paquete {package_name}", OK, str(version)))
        except Exception as exc:
            missing.append(package_name)
            checks.append(
                Check(
                    f"Paquete {package_name}",
                    FAIL,
                    f"no se pudo importar ({exc})",
                    "Ejecuta: python -m pip install -r requirements.txt",
                )
            )
    if missing:
        checks.append(
            Check(
                "Dependencias base",
                FAIL,
                "faltan: " + ", ".join(sorted(set(missing))),
                "Activa el entorno virtual e instala requirements.txt.",
            )
        )

    for module_name, package_name in optional:
        try:
            importlib.import_module(module_name)
            checks.append(Check(f"Opcional {package_name}", OK, "voz disponible"))
        except Exception:
            checks.append(
                Check(
                    f"Opcional {package_name}",
                    WARN,
                    "no disponible; la voz estará desactivada",
                    "Instala pyttsx3 si quieres salida de voz.",
                )
            )
    return checks


def _check_opencv_installation() -> Check:
    """Detecta el caso frecuente de dos paquetes OpenCV instalados a la vez."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str] = {}
    for package in ("opencv-contrib-python", "opencv-python"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue

    contrib = versions.get("opencv-contrib-python")
    plain = versions.get("opencv-python")
    if contrib and plain:
        return Check(
            "OpenCV",
            WARN,
            f"contrib {contrib} y opencv-python {plain} instalados",
            "Conserva solo opencv-contrib-python: python -m pip uninstall opencv-python",
        )
    if contrib:
        return Check("OpenCV", OK, f"contrib {contrib}")
    if plain:
        return Check(
            "OpenCV",
            WARN,
            f"opencv-python {plain}; MediaPipe usa contrib",
            "Ejecuta: python -m pip install -r requirements.txt",
        )
    return Check("OpenCV", WARN, "sin metadatos del paquete; cv2 sí se importó")


def _check_task() -> Check:
    if not TASK_PATH.exists():
        return Check(
            "Modelo MediaPipe",
            FAIL,
            f"falta {TASK_PATH.name}",
            "Ejecuta: python descargar_modelo.py",
        )
    size = TASK_PATH.stat().st_size
    if size < 1_000_000:
        return Check(
            "Modelo MediaPipe",
            FAIL,
            f"archivo incompleto ({size:,} bytes)",
            "Vuelve a descargarlo con: python descargar_modelo.py --forzar",
        )
    return Check("Modelo MediaPipe", OK, f"{size:,} bytes")


def _check_dataset() -> list[Check]:
    if not DATA_PATH.exists():
        hint = "Ejecuta 02_recolectar.py --alfabeto --persona p01 --sesion s01."
        if LEGACY_DATA_PATH.exists():
            hint = (
                "Existe data/muestras.csv antiguo. Migra con: python -m vozenmanos migrar "
                "--mapa PUNO_CERRADO=A --mapa INDICE_ARRIBA=D, o prueba: python -m vozenmanos demo"
            )
        return [
            Check(
                "Dataset del abecedario",
                WARN,
                f"aún no hay {DATA_PATH.name}",
                hint,
            )
        ]
    try:
        from .dataset import load_dataset, summarize

        df = load_dataset(DATA_PATH)
        summary = summarize(df)
    except Exception as exc:
        return [
            Check(
                "Dataset del abecedario",
                FAIL,
                f"no se pudo leer ({exc})",
                "Revisa data/abecedario.csv o crea un dataset nuevo.",
            )
        ]

    present = sum(1 for count in summary.letters.values() if count > 0)
    checks = [
        Check(
            "Dataset del abecedario",
            OK,
            f"{summary.total} muestras | {present}/{len(ALL_LETTERS)} letras | "
            f"personas={len(summary.people)} | sesiones={len(summary.sessions)}",
        )
    ]
    for alert in summary.warnings():
        checks.append(
            Check(
                "Calidad del dataset",
                WARN,
                alert,
                "Amplía el dataset con más letras, personas y sesiones.",
            )
        )
    return checks


def _check_model() -> list[Check]:
    if not MODEL_PATH.exists():
        return [
            Check(
                "Modelo entrenado",
                WARN,
                "todavía no existe models/clasificador.joblib",
                "Ejecuta: python 03_entrenar.py  (o prueba: python -m vozenmanos demo)",
            )
        ]
    try:
        from .recognition import GesturePredictor

        predictor = GesturePredictor(MODEL_PATH)
    except Exception as exc:
        return [
            Check(
                "Modelo entrenado",
                FAIL,
                f"no se pudo cargar ({exc})",
                "Vuelve a entrenar con python 03_entrenar.py.",
            )
        ]

    checks: list[Check] = []
    if predictor.n_features == MODEL_FEATURE_COUNT:
        checks.append(
            Check("Modelo entrenado", OK, f"{predictor.short_summary} | esquema geométrico")
        )
    elif predictor.n_features == 63:
        checks.append(
            Check(
                "Modelo entrenado",
                WARN,
                f"{predictor.short_summary} | esquema antiguo de 63 coordenadas",
                "Vuelve a entrenar para usar extensión/ángulos/distancia de dedos.",
            )
        )
    else:
        checks.append(
            Check(
                "Modelo entrenado",
                WARN,
                f"espera {predictor.n_features} características; el proyecto usa "
                f"{MODEL_FEATURE_COUNT}",
                "Vuelve a entrenar el modelo con el dataset actual.",
            )
        )

    if not predictor.metadata:
        checks.append(
            Check(
                "Metadatos del modelo",
                WARN,
                "no hay JSON de evaluación junto al modelo",
                "Vuelve a entrenar con 03_entrenar.py para generarlo.",
            )
        )

    letters = [label for label in predictor.classes if label in ALL_LETTERS]
    if not letters:
        checks.append(
            Check(
                "Clases del modelo",
                WARN,
                "el modelo no contiene letras del abecedario",
                "Recolecta letras y vuelve a entrenar; la demo rápida usa A, D y NEUTRO.",
            )
        )
    else:
        missing = [letter for letter in ALL_LETTERS if letter not in letters]
        detail = f"{len(letters)}/{len(ALL_LETTERS)} letras entrenadas"
        if missing:
            detail += f" | faltan: {', '.join(missing)}"
        checks.append(
            Check(
                "Clases del modelo",
                OK if not missing else WARN,
                detail,
                "Recolecta las letras faltantes para completar el abecedario.",
            )
        )

    try:
        from .dataset import load_dataset

        dataset_classes = {
            normalize_label(value)
            for value in load_dataset(DATA_PATH)["etiqueta"].astype(str)
            if normalize_label(value) in VALID_LABELS
        }
        model_classes = {
            normalize_label(value)
            for value in predictor.classes
            if normalize_label(value) in VALID_LABELS
        }
        if dataset_classes != model_classes:
            checks.append(
                Check(
                    "Clases del modelo",
                    WARN,
                    f"modelo={sorted(model_classes)} | dataset={sorted(dataset_classes)}",
                    "Vuelve a entrenar para alinear el modelo con el dataset actual.",
                )
            )
    except Exception:
        # El diagnóstico del dataset ya reporta su propio error.
        pass
    return checks


def _check_alphabet() -> Check:
    """Cobertura del abecedario a partir del dataset, si existe."""
    try:
        from .dataset import load_dataset, summarize

        summary = summarize(load_dataset(DATA_PATH))
    except Exception:
        return Check(
            "Cobertura del abecedario",
            WARN,
            "sin dataset para calcular cobertura",
            "Recolecta letras con 02_recolectar.py --alfabeto.",
        )
    complete = [letter for letter, count in summary.letters.items() if count >= 30]
    present = [letter for letter, count in summary.letters.items() if count > 0]
    missing = [letter for letter, count in summary.letters.items() if count == 0]
    dynamic = [letter for letter in DYNAMIC_LETTERS if summary.letters.get(letter, 0) > 0]
    detail = (
        f"{len(present)}/{len(ALL_LETTERS)} con muestras | "
        f"{len(complete)}/{len(ALL_LETTERS)} con 30+"
    )
    if missing:
        detail += f" | faltan {len(missing)}"
    hint = ""
    if missing:
        hint = "Completa las letras faltantes: " + ", ".join(missing[:12])
    if dynamic:
        hint += (
            (" " if hint else "")
            + "Letras con movimiento presentes: " + ", ".join(dynamic) + "."
        )
    return Check(
        "Cobertura del abecedario",
        OK if not missing else WARN,
        detail,
        hint,
    )


def _check_camera(index: int) -> Check:
    try:
        from .vision import camera

        cap = camera(index)
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("no se pudo leer un fotograma")
            height, width = frame.shape[:2]
        finally:
            cap.release()
        return Check("Cámara", OK, f"índice {index} · {width}x{height}")
    except Exception as exc:
        return Check(
            "Cámara",
            WARN,
            f"no disponible en índice {index} ({exc})",
            "Prueba otro índice con --camara 1 y revisa los permisos de cámara.",
        )


def _print_report(report: Report) -> None:
    labels = {OK: "[ OK ]", WARN: "[AVISO]", FAIL: "[FALLA]"}
    print(f"\nVozEnManos AI v{__version__} · diagnóstico del entorno")
    print("=" * 82)
    for check in report.checks:
        print(f"{labels[check.status]} {check.name:<28} {check.detail}")
    print("=" * 82)

    if report.failures:
        print(f"Resultado: {report.failures} fallo(s), {report.warnings} aviso(s).")
    elif report.warnings:
        print(f"Resultado: entorno operativo con {report.warnings} aviso(s).")
    else:
        print("Resultado: entorno listo para jugar y deletrear.")

    hints = []
    for check in report.checks:
        if check.status != OK and check.hint and check.hint not in hints:
            hints.append(check.hint)
    if hints:
        print("\nRecomendaciones:")
        for hint in hints:
            print(f"  - {hint}")


def run_checks(camera_index: int = 0, check_camera: bool = True) -> Report:
    report = Report()
    report.add(_check_python())
    for check in _check_packages():
        report.add(check)
    report.add(_check_opencv_installation())
    report.add(_check_task())
    for check in _check_dataset():
        report.add(check)
    for check in _check_model():
        report.add(check)
    report.add(_check_alphabet())
    if check_camera:
        report.add(_check_camera(camera_index))
    return report


def print_status() -> None:
    """Resumen breve para el menú interactivo y el comando ``estado``."""
    print(f"\nVozEnManos AI v{__version__} · Abecedario LSM")
    print(f"Proyecto: {ROOT}")
    print(f"Modelo MediaPipe: {'sí' if TASK_PATH.exists() else 'no'}")
    print(f"Dataset: {DATA_PATH}")

    try:
        from .dataset import load_dataset, summarize

        df = load_dataset(DATA_PATH)
        summary = summarize(df)
        present = [letter for letter, count in summary.letters.items() if count > 0]
        print(
            f"Muestras: {summary.total} | Letras con datos: {len(present)}/{len(ALL_LETTERS)} | "
            f"{len(summary.people)} persona(s) | {len(summary.sessions)} sesión(es)"
        )
        line = "  ".join(
            f"{letter}:{summary.letters.get(letter, 0)}" for letter in ALL_LETTERS
        )
        print(f"Conteo: {line}")
        alerts = summary.warnings()
        if alerts:
            print("Avisos del dataset:")
            for alert in alerts[:6]:
                print(f"  · {alert}")
    except Exception as exc:
        print(f"Dataset: no disponible ({exc})")

    try:
        from .recognition import GesturePredictor

        predictor = GesturePredictor(MODEL_PATH)
        print(f"Modelo: {predictor.detail_summary}")
        letters = [label for label in predictor.classes if label in ALL_LETTERS]
        print(f"Letras del modelo: {', '.join(letters) if letters else 'ninguna'}")
        accuracy = predictor.accuracy
        if accuracy is not None:
            print(f"Evaluación interna: {accuracy:.3f} ({predictor.evaluation_kind})")
        timestamp = predictor.metadata.get("fecha_utc")
        if timestamp:
            print(f"Entrenado: {timestamp}")
    except Exception as exc:
        print(f"Modelo: no disponible ({exc})")

    print("\nFlujo recomendado:")
    print("  python -m vozenmanos doctor")
    print("  python -m vozenmanos demo --solo-preparar   # prueba rápida A/D/NEUTRO")
    print("  python 02_recolectar.py --alfabeto --persona p01 --sesion s01")
    print("  python 03_entrenar.py")
    print("  python 06_jugar.py")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comprueba dependencias, dataset, modelo y cámara.")
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--sin-camara", action="store_true", help="Omitir la prueba de cámara")
    args = parser.parse_args(argv)
    report = run_checks(args.camara, check_camera=not args.sin_camara)
    _print_report(report)
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
