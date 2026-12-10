"""Punto de entrada unificado: ``python -m vozenmanos`` o ``vozenmanos``."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from . import __version__
from .config import DATA_PATH, LEGACY_DATA_PATH, MODEL_PATH


def _cmd_status(_args: argparse.Namespace) -> int:
    from .doctor import print_status

    print_status()
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import main as doctor_main

    argv = ["--camara", str(args.camara)]
    if args.sin_camara:
        argv.append("--sin-camara")
    return doctor_main(argv)


def _cmd_detect(args: argparse.Namespace) -> int:
    from .detection import main as detection_main

    return detection_main(["--camara", str(args.camara)])


def _cmd_collect(args: argparse.Namespace) -> int:
    from .collection import main as collection_main

    argv = [
        "--persona", args.persona,
        "--sesion", args.sesion,
        "--camara", str(args.camara),
        "--intervalo", str(args.intervalo),
        "--por-letra", str(args.por_letra),
        "--pausa", str(args.pausa),
        "--minimo", str(args.minimo),
        "--datos", str(args.datos),
    ]
    if args.etiqueta:
        argv.extend(["--etiqueta", args.etiqueta])
    if args.alfabeto:
        argv.append("--alfabeto")
    if args.letras:
        argv.extend(["--letras", args.letras])
    if args.faltantes:
        argv.append("--faltantes")
    if args.auto:
        argv.append("--auto")
    return collection_main(argv)


def _cmd_train(args: argparse.Namespace) -> int:
    from .training import main as training_main

    argv = [
        "--datos", str(args.datos),
        "--salida", str(args.salida),
        "--seed", str(args.seed),
    ]
    if args.incluir_otras:
        argv.append("--incluir-otras")
    return training_main(argv)


def _write_argv(args: argparse.Namespace, mode: str) -> list[str]:
    argv = [
        "--camara", str(args.camara),
        "--umbral", str(args.umbral),
        "--estabilidad", str(args.estabilidad),
        "--gracia", str(args.gracia),
        "--modo", mode,
    ]
    if getattr(args, "modelo", None) is not None:
        argv.extend(["--modelo", str(args.modelo)])
    if getattr(args, "nombre", ""):
        argv.extend(["--nombre", args.nombre])
    if getattr(args, "letras", ""):
        argv.extend(["--letras", args.letras])
    if getattr(args, "voz", False):
        argv.append("--voz")
    if getattr(args, "guardar", False):
        argv.append("--guardar")
    return argv


def _cmd_write(args: argparse.Namespace) -> int:
    from .inference import main as inference_main

    return inference_main(_write_argv(args, "escribir"))


def _cmd_practice(args: argparse.Namespace) -> int:
    from .inference import main as inference_main

    return inference_main(_write_argv(args, "practicar"))


def _cmd_recognize(args: argparse.Namespace) -> int:
    # Compatibilidad con la versión anterior.
    return _cmd_write(args)


def _cmd_ui(args: argparse.Namespace) -> int:
    from .app import main as app_main

    argv = [
        "--camara", str(args.camara),
        "--umbral", str(args.umbral),
        "--estabilidad", str(args.estabilidad),
        "--gracia", str(args.gracia),
    ]
    if getattr(args, "modelo", None) is not None:
        argv.extend(["--modelo", str(args.modelo)])
    if args.practicar:
        argv.append("--practicar")
    return app_main(argv)


def _game_argv(practicar: bool = False) -> list[str]:
    """Argumentos para los juegos del menú, con selección automática de modelo."""
    from .recognition import default_model_path

    model_path, used_demo = default_model_path()
    if used_demo:
        print(
            "El modelo principal todavía no contiene letras del abecedario. "
            f"Se usará la demo: {model_path.name}"
        )
    elif not model_path.exists():
        print(
            "Aún no hay modelo. Prepara la demo con: python -m vozenmanos demo "
            "o recolecta letras y ejecuta python 03_entrenar.py"
        )
    argv = ["--modelo", str(model_path)]
    if practicar:
        argv.append("--practicar")
    return argv


def _cmd_download(args: argparse.Namespace) -> int:
    from .download import main as download_main

    return download_main(["--forzar"] if args.forzar else [])


def _cmd_alphabet(_args: argparse.Namespace) -> int:
    from .doctor import print_status

    print_status()
    return 0


def _cmd_migrate(args: argparse.Namespace) -> int:
    from .dataset import DatasetError, migrate_dataset

    mapping: dict[str, str] = {}
    for item in args.mapa:
        if "=" not in item:
            print(f"Error: --mapa debe tener formato VIEJO=NUEVO; llegó {item!r}.")
            return 2
        old, new = item.split("=", 1)
        mapping[old.strip()] = new.strip()
    try:
        result = migrate_dataset(args.origen, args.salida, mapping, force=args.forzar)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return 1
    print(f"Dataset migrado: {result['destino']}")
    print(f"Muestras escritas: {result['escritas']}")
    print("Por clase:", result["por_clase"])
    if result["descartadas"]:
        print("Descartadas:", result["descartadas"])
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import main as demo_main

    argv = ["--camara", str(args.camara)]
    if args.solo_preparar:
        argv.append("--solo-preparar")
    if args.reentrenar:
        argv.append("--reentrenar")
    return demo_main(argv)


def _menu_collect() -> int:
    from .collection import main as collection_main

    print("\nRecolectar letras (Enter usa el valor sugerido).")
    mode = input("¿Qué recolectar? 1) Abecedario completo 2) Algunas letras 3) Una letra [1]: ").strip()
    person = input("Persona [p01]: ").strip() or "p01"
    session = input("Sesión [s01]: ").strip() or "s01"
    per_letter = input("Muestras por letra [40]: ").strip() or "40"
    argv = ["--persona", person, "--sesion", session, "--por-letra", per_letter]
    if mode == "2":
        letters = input("Letras (ej. ABCD o A,B,C): ").strip()
        if not letters:
            print("No se indicaron letras.")
            return 1
        argv.extend(["--letras", letters])
    elif mode == "3":
        label = input("Letra (A-Z): ").strip().upper()
        if not label:
            print("No se indicó la letra.")
            return 1
        argv.extend(["--etiqueta", label])
    else:
        argv.append("--alfabeto")
        if input("¿Solo letras con menos de 30 muestras? [s/N]: ").strip().lower().startswith("s"):
            argv.append("--faltantes")
    return collection_main(argv)


def _menu_write() -> int:
    from .inference import main as inference_main

    name = input("Nombre objetivo (Enter para modo libre): ").strip()
    voice = input("¿Activar voz? [s/N]: ").strip().lower().startswith("s")
    argv = ["--modo", "escribir"]
    if name:
        argv.extend(["--nombre", name])
    if voice:
        argv.append("--voz")
    return inference_main(argv)


def _menu_practice() -> int:
    from .inference import main as inference_main

    letters = input("Letras a practicar (Enter = todas las entrenadas): ").strip()
    voice = input("¿Activar voz? [s/N]: ").strip().lower().startswith("s")
    argv = ["--modo", "practicar"]
    if letters:
        argv.extend(["--letras", letters])
    if voice:
        argv.append("--voz")
    return inference_main(argv)


def _menu() -> int:
    print(f"\n{'=' * 66}")
    print(f" VozEnManos AI v{__version__} · Abecedario LSM · menú principal")
    print(f"{'=' * 66}")
    print(" 1) Diagnóstico del entorno")
    print(" 2) Probar cámara y detección de manos")
    print(" 3) Jugar a escribir tu nombre (interfaz)")
    print(" 4) Practicar letras (interfaz)")
    print(" 5) Recolectar letras del abecedario")
    print(" 6) Entrenar y evaluar el modelo")
    print(" 7) Escribir en ventana OpenCV")
    print(" 8) Practicar en ventana OpenCV")
    print(" 9) Ver progreso del abecedario")
    print("10) Demo rápida (A/D/NEUTRO)")
    print("11) Descargar modelo MediaPipe")
    print(" 0) Salir")

    while True:
        try:
            choice = input("\nOpción: ").strip().lstrip("\ufeff").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if choice in ("0", "q", "salir"):
            break
        try:
            if choice == "1":
                from .doctor import main as doctor_main
                code = doctor_main(["--camara", "0"])
            elif choice == "2":
                from .detection import main as detection_main
                code = detection_main([])
            elif choice == "3":
                from .app import main as app_main
                code = app_main(_game_argv())
            elif choice == "4":
                from .app import main as app_main
                code = app_main(_game_argv(practicar=True))
            elif choice == "5":
                code = _menu_collect()
            elif choice == "6":
                from .training import main as training_main
                code = training_main([])
            elif choice == "7":
                code = _menu_write()
            elif choice == "8":
                code = _menu_practice()
            elif choice == "9":
                from .doctor import print_status
                print_status()
                code = 0
            elif choice == "10":
                from .demo import main as demo_main
                code = demo_main([])
            elif choice == "11":
                from .download import main as download_main
                code = download_main([])
            else:
                print("Opción no válida.")
                continue
            if code:
                print(f"(El comando terminó con código {code}.)")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        except SystemExit as exc:
            if exc.code not in (0, None):
                print(f"(El comando terminó con código {exc.code}.)")
        except Exception as exc:
            print(f"Error inesperado: {exc}")
        try:
            input("\nPresiona Enter para volver al menú...")
        except (EOFError, KeyboardInterrupt):
            break
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .recognition import DEFAULT_DURATION, DEFAULT_GRACE, DEFAULT_THRESHOLD

    parser = argparse.ArgumentParser(
        prog="vozenmanos",
        description="Deletreo del abecedario LSM con visión artificial y juegos.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="comando")

    sub.add_parser("menu", help="Abrir el menú interactivo (opción por defecto)")

    p_doctor = sub.add_parser("doctor", help="Comprobar dependencias, dataset, modelo y cámara")
    p_doctor.add_argument("--camara", type=int, default=0)
    p_doctor.add_argument("--sin-camara", action="store_true")

    p_detect = sub.add_parser("detectar", help="Probar cámara y landmarks")
    p_detect.add_argument("--camara", type=int, default=0)

    p_collect = sub.add_parser("recolectar", help="Grabar letras por persona y sesión")
    p_collect.add_argument("--persona", required=True)
    p_collect.add_argument("--sesion", required=True)
    p_collect.add_argument("--etiqueta")
    p_collect.add_argument("--alfabeto", action="store_true")
    p_collect.add_argument("--letras")
    p_collect.add_argument("--faltantes", action="store_true")
    p_collect.add_argument("--minimo", type=int, default=30)
    p_collect.add_argument("--por-letra", type=int, default=40)
    p_collect.add_argument("--pausa", type=float, default=2.5)
    p_collect.add_argument("--intervalo", type=float, default=0.12)
    p_collect.add_argument("--auto", action="store_true")
    p_collect.add_argument("--datos", type=Path, default=DATA_PATH)
    p_collect.add_argument("--camara", type=int, default=0)

    p_train = sub.add_parser("entrenar", help="Entrenar y evaluar el clasificador")
    p_train.add_argument("--datos", type=Path, default=DATA_PATH)
    p_train.add_argument("--salida", type=Path, default=MODEL_PATH)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--incluir-otras", action="store_true")

    p_write = sub.add_parser("escribir", help="Escribir un nombre en una ventana OpenCV")
    p_write.add_argument("--camara", type=int, default=0)
    p_write.add_argument("--umbral", type=float, default=DEFAULT_THRESHOLD)
    p_write.add_argument("--estabilidad", type=float, default=DEFAULT_DURATION)
    p_write.add_argument("--gracia", type=float, default=DEFAULT_GRACE)
    p_write.add_argument("--modelo", type=Path, default=None)
    p_write.add_argument("--nombre", default="")
    p_write.add_argument("--letras", default="")
    p_write.add_argument("--voz", action="store_true")
    p_write.add_argument("--guardar", action="store_true")

    p_practice = sub.add_parser("practicar", help="Practicar letras con puntaje en OpenCV")
    p_practice.add_argument("--camara", type=int, default=0)
    p_practice.add_argument("--umbral", type=float, default=DEFAULT_THRESHOLD)
    p_practice.add_argument("--estabilidad", type=float, default=DEFAULT_DURATION)
    p_practice.add_argument("--gracia", type=float, default=DEFAULT_GRACE)
    p_practice.add_argument("--modelo", type=Path, default=None)
    p_practice.add_argument("--letras", default="")
    p_practice.add_argument("--voz", action="store_true")
    p_practice.add_argument("--guardar", action="store_true")

    p_recognize = sub.add_parser("reconocer", help="Compatibilidad: escribir en OpenCV")
    p_recognize.add_argument("--camara", type=int, default=0)
    p_recognize.add_argument("--umbral", type=float, default=DEFAULT_THRESHOLD)
    p_recognize.add_argument("--estabilidad", type=float, default=DEFAULT_DURATION)
    p_recognize.add_argument("--gracia", type=float, default=DEFAULT_GRACE)
    p_recognize.add_argument("--voz", action="store_true")
    p_recognize.add_argument("--modelo", type=Path, default=None)
    p_recognize.add_argument("--nombre", default="")
    p_recognize.add_argument("--letras", default="")
    p_recognize.add_argument("--guardar", action="store_true")

    p_ui = sub.add_parser("interfaz", help="Abrir la interfaz de escritorio")
    p_ui.add_argument("--camara", type=int, default=0)
    p_ui.add_argument("--umbral", type=float, default=DEFAULT_THRESHOLD)
    p_ui.add_argument("--estabilidad", type=float, default=DEFAULT_DURATION)
    p_ui.add_argument("--gracia", type=float, default=DEFAULT_GRACE)
    p_ui.add_argument("--modelo", type=Path, default=None)
    p_ui.add_argument("--practicar", action="store_true")

    p_migrate = sub.add_parser("migrar", help="Migrar un dataset antiguo al abecedario")
    p_migrate.add_argument("--origen", type=Path, default=LEGACY_DATA_PATH)
    p_migrate.add_argument("--salida", type=Path, default=DATA_PATH)
    p_migrate.add_argument("--mapa", action="append", default=[],
                           help="Mapeo VIEJO=NUEVO; se puede repetir")
    p_migrate.add_argument("--forzar", action="store_true")

    p_demo = sub.add_parser("demo", help="Preparar y abrir una demo rápida A/D/NEUTRO")
    p_demo.add_argument("--camara", type=int, default=0)
    p_demo.add_argument("--solo-preparar", action="store_true")
    p_demo.add_argument("--reentrenar", action="store_true")

    p_download = sub.add_parser("descargar", help="Descargar el modelo oficial de manos")
    p_download.add_argument("--forzar", action="store_true")

    sub.add_parser("alfabeto", help="Mostrar cobertura y progreso del abecedario")
    sub.add_parser("estado", help="Mostrar un resumen del dataset y del modelo")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.comando in (None, "menu"):
        return _menu()

    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "doctor": _cmd_doctor,
        "detectar": _cmd_detect,
        "recolectar": _cmd_collect,
        "entrenar": _cmd_train,
        "escribir": _cmd_write,
        "practicar": _cmd_practice,
        "reconocer": _cmd_recognize,
        "interfaz": _cmd_ui,
        "migrar": _cmd_migrate,
        "demo": _cmd_demo,
        "descargar": _cmd_download,
        "alfabeto": _cmd_alphabet,
        "estado": _cmd_status,
    }
    handler = handlers.get(args.comando)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return handler(args)
    except KeyboardInterrupt:
        print("\nCancelado.")
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
