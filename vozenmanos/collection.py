"""Recolector del abecedario por persona y sesión.

Dos modos:

- Una sola letra (``--etiqueta A``), con guardado manual o automático.
- Guiado (``--alfabeto`` o ``--letras``): muestra cada letra, cuenta atrás y
  guarda muestras automáticamente hasta completar el objetivo.

Solo guarda coordenadas normalizadas, nunca imágenes ni vídeo.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from time import monotonic

import cv2

from .config import ALL_LETTERS, DATA_PATH
from .dataset import (
    DatasetError,
    SampleWriter,
    letter_progress,
    load_dataset,
    validate_identifier,
    validate_label,
)
from .letters import (
    ascii_text,
    is_dynamic,
    letter_hint,
    letter_hud,
    parse_letters,
    sort_letters,
)
from .vision import (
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

GREEN = (60, 235, 160)
CYAN = (60, 235, 250)
AMBER = (70, 180, 250)
WHITE = (235, 245, 255)
MUTED = (150, 170, 195)


def _pending_labels(path: Path, minimum: int) -> list[str]:
    """Letras con menos de ``minimum`` muestras en el dataset actual."""
    try:
        df = load_dataset(path)
        counts = letter_progress(df)
    except Exception:
        return list(ALL_LETTERS)
    return [letter for letter in ALL_LETTERS if counts.get(letter, 0) < minimum]


def _select_labels(args: argparse.Namespace) -> tuple[list[str], bool]:
    if args.etiqueta:
        if args.alfabeto or args.letras:
            raise SystemExit("--etiqueta no se combina con --alfabeto ni --letras.")
        if args.faltantes:
            raise SystemExit("--faltantes solo se usa en modo guiado.")
        return [validate_label(args.etiqueta)], False

    if not args.alfabeto and not args.letras:
        raise SystemExit("Indica --etiqueta, --alfabeto o --letras.")

    if args.alfabeto and args.letras:
        raise SystemExit("Usa --alfabeto o --letras, no ambos.")

    if args.alfabeto:
        labels = list(ALL_LETTERS)
    else:
        try:
            labels = parse_letters(args.letras)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if not labels:
        raise SystemExit("No se seleccionó ninguna letra.")

    if args.faltantes:
        pending = set(_pending_labels(Path(args.datos), args.minimo))
        labels = [letter for letter in labels if letter in pending]
    return sort_letters(labels), True


def _big_letter(frame, label: str) -> None:
    height, width = frame.shape[:2]
    text = letter_hud(label)
    scale = 4.2 if len(text) == 1 else 3.0
    thickness = 8 if len(text) == 1 else 6
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x = max(12, width - text_width - 30)
    y = max(text_height + 24, 160)
    cv2.putText(frame, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (8, 16, 28), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                CYAN, thickness, cv2.LINE_AA)


def _render(
    frame,
    label: str,
    lines: list[str],
    saved: int,
    target: int | None,
    paused: bool,
    flash: str,
    flash_until: float,
    available: list[str] | None,
) -> None:
    banner(frame, lines)
    _big_letter(frame, label)
    if target:
        progress_bar(frame, saved / max(1, target), origin=(24, 196), size=(260, 12),
                     color=GREEN if saved >= target else CYAN)
    if flash and monotonic() < flash_until:
        banner(frame, [flash], origin=(24, 244), color=GREEN)
    alphabet_strip(frame, current=label, available=available)


def _capture(
    cap,
    detector,
    clock,
    writer: SampleWriter,
    label: str,
    person: str,
    session: str,
    target: int | None,
    intervalo: float,
    countdown: float,
    auto_start: bool,
    allow_skip: bool,
    available: list[str] | None,
) -> tuple[int, str]:
    """Captura muestras de una letra. Devuelve (guardadas, acción)."""
    saved = 0
    paused = False
    auto = bool(auto_start)
    last_save = 0.0
    flash = ""
    flash_until = 0.0
    start = monotonic()
    hint = ascii_text(letter_hint(label))
    dynamic_note = " | MOVIMIENTO: revisa la lamina" if is_dynamic(label) else ""

    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("No se pudo leer un fotograma de la cámara.")
        frame, result = process_frame(detector, frame, clock)
        vector = features(result)
        draw(frame, result)
        now = monotonic()
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            return saved, "quit"
        if allow_skip and key in (ord("n"), ord("N")):
            return saved, "skip"
        if key in (ord("p"), ord("P")):
            paused = not paused
        if not target and key in (ord("r"), ord("R")):
            auto = not auto
            last_save = 0.0
        if key in (ord("s"), ord("S"), 32):
            if vector is None:
                flash = "Sin mano: no se guardo la muestra"
                flash_until = now + 1.0
            else:
                writer.add(label, person, session, vector)
                saved += 1
                last_save = now
                flash = "Muestra guardada"
                flash_until = now + 0.6

        ready = countdown <= 0 or now - start >= countdown
        if ready and auto and not paused and vector is not None and now - last_save >= intervalo:
            writer.add(label, person, session, vector)
            saved += 1
            last_save = now
            flash = "Muestra guardada"
            flash_until = now + 0.45

        remaining = max(0.0, countdown - (now - start))
        if countdown > 0 and remaining > 0:
            lines = [
                f"Preparate para la letra {letter_hud(label)}  ({remaining:.1f} s)",
                f"Persona: {person} | Sesion: {session}",
                f"Guia: {hint[:66]}",
                "Q: salir | N: saltar",
            ]
        else:
            lines = [
                f"Letra: {letter_hud(label)}{dynamic_note}",
                f"Persona: {person} | Sesion: {session} | AUTO: {'SI' if auto and not paused else 'NO'}",
                f"Muestras: {saved}" + (f" / {target}" if target else ""),
                f"Guia: {hint[:66]}",
                "S: guardar | P: pausa | R: auto | N: saltar | Q: salir",
            ]
        _render(frame, label, lines, saved, target, paused, flash, flash_until, available)
        cv2.imshow("VozEnManos | Abecedario LSM", frame)

        if target is not None and saved >= target:
            return saved, "next"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recolecta muestras de letras LSM por persona y sesión."
    )
    parser.add_argument("--persona", required=True, help="Identificador anonimizado, p. ej. p01")
    parser.add_argument("--sesion", required=True, help="Identificador de sesión, p. ej. s01")
    parser.add_argument("--etiqueta", help="Una sola letra: A, B, C...")
    parser.add_argument("--alfabeto", action="store_true", help="Recorrer todo el abecedario")
    parser.add_argument("--letras", help="Subconjunto: ABCD, A,B,C o A,B,NEUTRO")
    parser.add_argument("--faltantes", action="store_true",
                        help="En modo guiado, recolectar solo letras por debajo de --minimo")
    parser.add_argument("--minimo", type=int, default=30,
                        help="Muestras mínimas para considerar completa una letra")
    parser.add_argument("--por-letra", type=int, default=40,
                        help="Muestras objetivo por letra en modo guiado")
    parser.add_argument("--intervalo", type=float, default=0.12,
                        help="Segundos entre muestras automáticas")
    parser.add_argument("--pausa", type=float, default=2.5,
                        help="Segundos de preparación antes de cada letra guiada")
    parser.add_argument("--auto", action="store_true", help="Iniciar con auto-guardado en modo de una letra")
    parser.add_argument("--datos", type=Path, default=DATA_PATH, help="CSV de destino")
    parser.add_argument("--camara", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        person = validate_identifier(args.persona, "persona")
        session = validate_identifier(args.sesion, "sesion")
        labels, guided = _select_labels(args)
    except DatasetError as exc:
        parser.error(str(exc))
    except SystemExit as exc:
        parser.error(str(exc))
    if args.intervalo <= 0:
        parser.error("--intervalo debe ser positivo")
    if args.pausa < 0:
        parser.error("--pausa no puede ser negativa")
    if guided and args.por_letra <= 0:
        parser.error("--por-letra debe ser positivo")
    if args.minimo <= 0:
        parser.error("--minimo debe ser positivo")
    if not labels:
        print("No hay letras pendientes con el filtro actual.")
        return 0

    cap = None
    saved_by_label: dict[str, int] = {}
    try:
        with SampleWriter(args.datos) as writer:
            cap = camera(args.camara)
            clock = VideoClock()
            with landmarker() as detector:
                for index, label in enumerate(labels, start=1):
                    print(f"\n[{index}/{len(labels)}] Letra {label}")
                    target = args.por_letra if guided else None
                    count, action = _capture(
                        cap=cap,
                        detector=detector,
                        clock=clock,
                        writer=writer,
                        label=label,
                        person=person,
                        session=session,
                        target=target,
                        intervalo=args.intervalo,
                        countdown=args.pausa if guided else 0.0,
                        auto_start=True if guided else bool(args.auto),
                        allow_skip=guided,
                        available=labels if guided else None,
                    )
                    saved_by_label[label] = count
                    if action == "quit":
                        print("Recolección interrumpida por el usuario.")
                        break
                    if action == "skip":
                        print(f"Letra {label} saltada.")
                        continue
                    print(f"Guardadas {count} muestras de {label}.")
    except KeyboardInterrupt:
        pass
    except DatasetError as exc:
        print(f"Error en el dataset: {exc}")
        return 1
    except Exception as exc:
        print(f"No se pudo iniciar la recolección: {exc}")
        return 1
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    total = sum(saved_by_label.values())
    print(f"\nGuardadas: {total} muestras en {args.datos}")
    if saved_by_label:
        detail = ", ".join(f"{label}={count}" for label, count in saved_by_label.items() if count)
        if detail:
            print(f"Detalle: {detail}")
    if total:
        print("Siguiente paso: python 03_entrenar.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
