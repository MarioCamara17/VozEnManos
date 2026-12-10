"""Prueba de cámara y detección de los 21 landmarks del abecedario."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from time import monotonic

import cv2

from .vision import VideoClock, banner, camera, draw, landmarker, process_frame


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detecta una mano con MediaPipe.")
    parser.add_argument("--camara", type=int, default=0, help="Índice de la cámara")
    args = parser.parse_args(argv)

    cap = None
    fps = 0.0
    frames = 0
    fps_start = monotonic()
    try:
        cap = camera(args.camara)
        clock = VideoClock()
        with landmarker() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("No se pudo leer un fotograma de la cámara.")
                    return 1
                frame, result = process_frame(detector, frame, clock)
                draw(frame, result)

                frames += 1
                now = monotonic()
                if now - fps_start >= 0.8:
                    fps = frames / (now - fps_start)
                    frames = 0
                    fps_start = now

                status = (
                    f"Mano detectada | {fps:.0f} FPS"
                    if result.hand_landmarks
                    else "Acerca tu mano a la camara"
                )
                banner(
                    frame,
                    [
                        "VozEnManos AI | Abecedario LSM | Deteccion de manos",
                        "Haz una letra frente a la camara | ESC / Q: salir",
                        status,
                    ],
                )
                cv2.imshow("VozEnManos | Deteccion", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"No se pudo iniciar la detección: {exc}")
        return 1
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
