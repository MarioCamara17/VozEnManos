"""Deletreo y práctica de letras en una ventana de OpenCV.

Dos modos:
- ``escribir``: acumula letras confirmadas; si se pasa ``--nombre``, convierte
  el ejercicio en un reto guiado.
- ``practicar``: muestra una letra objetivo y lleva puntaje, racha y errores.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2

from .config import MODEL_PATH, TRANSCRIPTS_DIR
from .letters import (
    ascii_text,
    available_letters,
    letter_hint,
    letter_hud,
    letter_name,
    letter_tip,
    parse_letters,
)
from .recognition import (
    DEFAULT_DURATION,
    DEFAULT_GRACE,
    DEFAULT_THRESHOLD,
    GesturePredictor,
    ModelLoadError,
    SmoothedPredictor,
    StabilityFilter,
    default_model_path,
)
from .speech import SpeechWorker
from .spelling import LetterTyper, NameGame, PracticeGame
from .vision import (
    VideoClock,
    alphabet_strip,
    banner,
    big_letter,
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
RED = (120, 120, 245)
WHITE = (235, 245, 255)


def _save_transcript(text: str, target: str = "") -> Path:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = TRANSCRIPTS_DIR / f"deletreo_{stamp}.txt"
    path.write_text(
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}\n"
        f"Objetivo: {target or '(modo libre)'}\n"
        f"Texto: {text}\n",
        encoding="utf-8",
    )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Escribe o practica letras LSM en vivo.")
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--umbral", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--estabilidad", type=float, default=DEFAULT_DURATION,
                        help="Segundos necesarios para confirmar la letra")
    parser.add_argument("--gracia", type=float, default=DEFAULT_GRACE,
                        help="Tolerancia ante pérdidas breves de detección")
    parser.add_argument("--modelo", type=Path, default=MODEL_PATH)
    parser.add_argument("--modo", choices=("escribir", "practicar"), default="escribir")
    parser.add_argument("--nombre", default="", help="Nombre objetivo para el reto")
    parser.add_argument("--letras", default="", help="Letras para practicar: ABCD o A,B,C")
    parser.add_argument("--voz", action="store_true", help="Pronunciar letras y resultados")
    parser.add_argument("--guardar", action="store_true", help="Guardar el texto en data/transcripciones")
    args = parser.parse_args(argv)
    if not 0 < args.umbral <= 1:
        parser.error("--umbral debe estar entre 0 y 1")
    if args.estabilidad <= 0 or args.gracia < 0:
        parser.error("--estabilidad debe ser positiva y --gracia no negativa")

    model_path = Path(args.modelo)
    if model_path == MODEL_PATH:
        resolved, used_demo = default_model_path()
        if used_demo:
            print(
                "El modelo principal todavía no contiene letras del abecedario. "
                f"Se usará la demo: {resolved.name}"
            )
            model_path = resolved

    try:
        predictor = GesturePredictor(model_path)
    except ModelLoadError as exc:
        print(f"Error: {exc}")
        return 1
    smoothed = SmoothedPredictor(predictor, window=5)
    letters = available_letters(predictor.classes)
    if not letters:
        print("El modelo no contiene letras del abecedario. Entrena con: python 03_entrenar.py")
        return 1

    if args.modo == "practicar":
        selected = parse_letters(args.letras) if args.letras else letters
        selected = [letter for letter in selected if letter in letters]
        if not selected:
            print("No hay letras practicables con ese modelo o selección.")
            return 1
        game = PracticeGame(selected)
        print(f"Modo práctica. Letra objetivo inicial: {game.target}")
    else:
        game = NameGame(args.nombre, available=set(letters))
        if args.nombre and game.missing_letters:
            print(
                "El modelo aún no reconoce estas letras del nombre: "
                + ", ".join(game.missing_letters)
                + ". Recolecta esas letras o usa otro nombre."
            )
            return 1
        if game.target:
            print(f"Reto: escribe {game.target}")
        else:
            print("Modo libre: deletrea tu nombre y pulsa F para finalizar.")

    speech = SpeechWorker() if args.voz else None
    stability = StabilityFilter(args.umbral, args.estabilidad, args.gracia)
    typer = LetterTyper(stability, args.gracia)
    feedback = ""
    feedback_until = 0.0
    feedback_color = WHITE
    saved_text = ""
    cap = None

    def say(text: str) -> None:
        if speech is not None:
            speech.say(text)

    try:
        cap = camera(args.camara)
        clock = VideoClock()
        with landmarker() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("No se pudo leer un fotograma de la webcam.")
                    return 1
                frame, result = process_frame(detector, frame, clock)
                vector = features(result)
                draw(frame, result)
                now = monotonic()

                label: str | None = None
                score = 0.0
                if vector is not None:
                    label, score, _ = smoothed.predict(vector)
                else:
                    smoothed.reset()

                commit, state = typer.update(label, score, vector is not None, now)
                if commit is not None:
                    if args.modo == "practicar":
                        event = game.accept(commit.label)
                        if event.kind == "correct":
                            feedback = f"Correcto +{event.score} puntos"
                            feedback_color = GREEN
                            say("Correcto")
                        elif event.kind == "wrong":
                            feedback = f"Era {letter_hud(event.target)}"
                            feedback_color = RED
                            say(f"Era {letter_name(event.target)}")
                        feedback_until = now + 1.2
                    else:
                        event = game.accept(commit.label)
                        if event.kind in ("added", "correct"):
                            feedback = f"Letra {letter_hud(commit.label)}"
                            feedback_color = GREEN
                            say(letter_name(commit.label))
                            feedback_until = now + 0.9
                        elif event.kind == "wrong":
                            feedback = f"Esperaba {letter_hud(event.expected)}"
                            feedback_color = RED
                            say(f"Esperaba {letter_name(event.expected)}")
                            feedback_until = now + 1.2
                        elif event.kind == "complete":
                            feedback = f"¡Muy bien, {ascii_text(game.text)}!"
                            feedback_color = GREEN
                            say(f"Muy bien, {game.text}")
                            feedback_until = now + 3.0
                            if args.guardar:
                                _save_transcript(game.text, game.target)
                                saved_text = game.text

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (8, 127) and args.modo == "escribir":
                    removed = game.undo()
                    if removed:
                        feedback = f"Borrada {letter_hud(removed)}"
                        feedback_color = AMBER
                        feedback_until = now + 0.9
                if key in (ord("c"), ord("C")):
                    if args.modo == "escribir":
                        game.clear()
                        saved_text = ""
                        feedback = "Texto limpiado"
                    else:
                        game.score = game.hits = game.mistakes = game.streak = 0
                        game.next_letter()
                        feedback = "Puntaje reiniciado"
                    feedback_color = AMBER
                    feedback_until = now + 0.9
                if key in (ord("n"), ord("N")) and args.modo == "practicar":
                    game.next_letter()
                    feedback = "Nueva letra"
                    feedback_color = CYAN
                    feedback_until = now + 0.9
                if key in (13, 10):
                    if args.modo == "escribir" and game.text:
                        say(game.text)
                    elif args.modo == "practicar" and game.target:
                        say(letter_name(game.target))
                if key in (ord("s"), ord("S")) and args.modo == "escribir" and game.text:
                    path = _save_transcript(game.text, game.target)
                    saved_text = game.text
                    feedback = f"Guardado: {path.name}"
                    feedback_color = GREEN
                    feedback_until = now + 1.6
                if key in (ord("f"), ord("F")) and args.modo == "escribir" and game.text:
                    feedback = f"¡Muy bien, {ascii_text(game.text)}!"
                    feedback_color = GREEN
                    feedback_until = now + 2.5
                    say(f"Muy bien, {game.text}")
                    if args.guardar:
                        _save_transcript(game.text, game.target)
                        saved_text = game.text

                if args.modo == "practicar":
                    target = game.target
                    hint = ascii_text(letter_hint(target))
                    tip = ascii_text(letter_tip(target))
                    lines = [
                        "VozEnManos AI | Practica de letras | Q: salir",
                        f"Modelo: {predictor.short_summary}",
                        f"Objetivo: {letter_hud(target)} | Puntaje: {game.score} | Racha: {game.streak}",
                        f"Prediccion: {letter_hud(label) if label else '-'} | Score: {score:.2f} | "
                        f"Estable: {'SI' if state.stable else 'NO'}",
                        f"Guia: {hint[:64]}",
                        f"Tip: {tip[:64]}",
                        "N: nueva letra | C: reiniciar puntaje | Enter: pronunciar",
                    ]
                    big_letter(frame, letter_hud(target), color=GREEN)
                else:
                    expected = letter_hud(game.expected) if game.expected else "-"
                    target_text = ascii_text(game.target) or "LIBRE"
                    lines = [
                        "VozEnManos AI | Abecedario LSM | Q: salir",
                        f"Modelo: {predictor.short_summary}",
                        f"Reto: {target_text} | Siguiente: {expected} | "
                        f"{game.index}/{len(game.target) if game.target else '-'}",
                        f"Prediccion: {letter_hud(label) if label else '-'} | Score: {score:.2f} | "
                        f"Estable: {'SI' if state.stable else 'NO'}",
                        f"Texto: {ascii_text(game.text) or '-'}",
                        "S: guardar | Enter: pronunciar | F: finalizar | C: limpiar",
                    ]
                    big_letter(frame, letter_hud(label) if label else "", color=CYAN)

                banner(frame, lines)
                progress_bar(
                    frame,
                    state.elapsed / args.estabilidad,
                    origin=(24, 226),
                    size=(260, 12),
                    color=GREEN if state.stable else CYAN,
                )
                if feedback and now < feedback_until:
                    banner(frame, [feedback], origin=(24, 276), color=feedback_color)
                alphabet_strip(frame, current=label, available=letters)
                cv2.imshow("VozEnManos | Abecedario LSM", frame)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"Error durante el deletreo: {exc}")
        return 1
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if speech is not None:
            speech.close()

    if args.modo == "escribir" and game.text:
        print(f"Texto final: {game.text}")
        if args.guardar and game.text != saved_text:
            print(f"Transcripción guardada en: {_save_transcript(game.text, game.target)}")
    elif args.modo == "practicar":
        print(f"Puntaje final: {game.score} | Aciertos: {game.hits} | Errores: {game.mistakes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
