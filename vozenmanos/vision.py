"""Visión del MVP: cámara, 21 landmarks y dibujo del HUD.

El objetivo sigue siendo una mano y una pose estática. Este módulo no decide
qué significa un gesto: solo obtiene la representación numérica que usa el
clasificador.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from time import monotonic
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from .config import FEATURE_COUNT, TASK_PATH
from .letters import ALL_LETTERS, letter_hud, normalize_label

# Conexiones entre los 21 puntos: muñeca, pulgar, índice, medio, anular, meñique.
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def camera(index: int = 0) -> cv2.VideoCapture:
    """Abre la cámara con un backend razonable para Windows.

    Se solicita MJPG a 960x540 y 30 fps: muchos navegadores web entregan vídeo
    sin comprimir a esa resolución y bajan a ~10 fps. Si el dispositivo ignora
    estas propiedades, OpenCV sigue funcionando con lo que negocie.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            "No fue posible abrir la cámara. Comprueba permisos, conexión e índice --camara."
        )
    # El fourcc debe fijarse antes del tamaño en algunos drivers de Windows.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # Algunos backends ignoran esta propiedad; no es un error si ocurre.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def landmarker():
    """Crea el Hand Landmarker oficial de MediaPipe."""
    if not TASK_PATH.exists():
        raise FileNotFoundError(
            "Falta models/hand_landmarker.task; ejecuta: python descargar_modelo.py"
        )
    if TASK_PATH.stat().st_size < 1_000_000:
        raise RuntimeError(
            "El archivo hand_landmarker.task parece incompleto. "
            "Vuelve a descargarlo con: python descargar_modelo.py --forzar"
        )
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(TASK_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


class VideoClock:
    """Reloj monótono en milisegundos que MediaPipe exige para vídeo."""

    def __init__(self) -> None:
        self.start = monotonic()
        self.last = -1

    def ms(self) -> int:
        now = int((monotonic() - self.start) * 1000)
        self.last = max(now, self.last + 1)
        return self.last


def process_frame(
    detector: Any,
    frame: np.ndarray,
    clock: VideoClock,
    max_width: int | None = None,
):
    """Aplica el efecto espejo y detecta la mano en un fotograma BGR.

    ``max_width`` reduce solo la copia que consume MediaPipe. Los landmarks son
    coordenadas normalizadas, así que se pueden dibujar sobre el fotograma
    original y ``features`` no cambia. En la interfaz esto reduce el costo de
    detección sin perder resolución de vídeo.
    """
    # Una vista espejo es más intuitiva; conservarla idéntica en todos los scripts.
    mirror = cv2.flip(frame, 1)
    detect_frame = mirror
    if max_width and mirror.shape[1] > max_width:
        ratio = max_width / float(mirror.shape[1])
        target = (max_width, max(1, int(round(mirror.shape[0] * ratio))))
        detect_frame = cv2.resize(mirror, target, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = detector.detect_for_video(mp_img, clock.ms())
    return mirror, result


def features(result: Any) -> np.ndarray | None:
    """Trasladar a la muñeca y escalar por tamaño de palma; 63 floats.

    La normalización reduce diferencias de posición y tamaño, pero no elimina
    toda la variación de perspectiva/rotación ni equivale a 3D métrico. Puede
    fallar en señas que dependen de rostro, torso o dos manos.
    """
    if not getattr(result, "hand_landmarks", None):
        return None
    lms = result.hand_landmarks[0]
    p = np.asarray([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
    if p.shape != (21, 3):
        return None
    origin = p[0].copy()
    centered = p - origin
    palm_scale = float(np.mean([np.linalg.norm(p[k, :2] - origin[:2]) for k in (5, 9, 13, 17)]))
    if palm_scale < 1e-6:
        return None
    vec = (centered / palm_scale).reshape(-1)
    if vec.size != FEATURE_COUNT or not np.isfinite(vec).all():
        return None
    return vec


def draw(frame: np.ndarray, result: Any) -> None:
    """Dibuja la mano detectada sobre el fotograma (in-place)."""
    if not getattr(result, "hand_landmarks", None):
        return
    h, w = frame.shape[:2]
    lm = result.hand_landmarks[0]
    pos = [(int(pt.x * w), int(pt.y * h)) for pt in lm]
    for a, b in CONNECTIONS:
        cv2.line(frame, pos[a], pos[b], (255, 195, 40), 2, cv2.LINE_AA)
    for i, p in enumerate(pos):
        cv2.circle(frame, p, 4 if i else 7, (60, 235, 250), -1, cv2.LINE_AA)


def hud_color(color: str | Sequence[int] | None) -> tuple[int, int, int]:
    """Normaliza colores del HUD a una tupla BGR de 3 canales.

    La interfaz usa colores Tk ``#RRGGBB``; OpenCV espera BGR. Aceptar ambos
    evita el error ``Scalar value for argument 'color' is longer than 4`` cuando
    se pasa un string hexadecimal directamente a ``cv2.putText``.
    """
    if color is None:
        return (255, 255, 255)
    if isinstance(color, str):
        hex_color = color.strip().lstrip("#")
        if len(hex_color) == 6:
            try:
                r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
                return (b, g, r)
            except ValueError:
                pass
        return (255, 255, 255)
    try:
        values = [int(channel) for channel in color]
    except (TypeError, ValueError):
        return (255, 255, 255)
    if len(values) >= 3:
        return (values[0], values[1], values[2])
    return (255, 255, 255)


def banner(
    frame: np.ndarray,
    lines: Iterable[str],
    origin: tuple[int, int] = (24, 36),
    color: str | Sequence[int] | None = (255, 255, 255),
) -> None:
    """Dibuja un panel translúcido con varias líneas de texto legibles.

    OpenCV no renderiza bien tildes con la fuente Hershey; los textos del HUD
    deben escribirse sin acentos.
    """
    rendered = [str(line) for line in lines if str(line)]
    if not rendered:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    color_bgr = hud_color(color)
    scale = 0.62
    thickness = 2
    line_height = 31
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in rendered]
    max_w = max(size[0] for size in sizes)
    x0 = max(0, origin[0] - 16)
    y0 = max(0, origin[1] - 27)
    x1 = min(frame.shape[1] - 1, x0 + max_w + 32)
    y1 = min(frame.shape[0] - 1, y0 + line_height * len(rendered) + 22)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (12, 22, 39), -1)
    blended = cv2.addWeighted(overlay, 0.70, frame, 0.30, 0)
    frame[:] = blended

    for i, line in enumerate(rendered):
        y = origin[1] + i * line_height
        cv2.putText(frame, line, (origin[0] + 1, y + 1), font, scale, (0, 0, 0),
                    thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, line, (origin[0], y), font, scale, color_bgr,
                    thickness, cv2.LINE_AA)


def progress_bar(
    frame: np.ndarray,
    value: float,
    origin: tuple[int, int] = (24, 118),
    size: tuple[int, int] = (280, 12),
    color: str | Sequence[int] | None = (60, 235, 250),
) -> None:
    """Dibuja una barra de progreso sencilla para la retención de una letra."""
    color_bgr = hud_color(color)
    x, y = origin
    width, height = size
    width = max(40, min(width, frame.shape[1] - x - 8))
    filled = int(width * max(0.0, min(1.0, float(value))))
    cv2.rectangle(frame, (x, y), (x + width, y + height), (22, 38, 58), -1)
    if filled:
        cv2.rectangle(frame, (x, y), (x + filled, y + height), color_bgr, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (90, 115, 145), 1)


def big_letter(
    frame: np.ndarray,
    text: str,
    color: str | Sequence[int] | None = (60, 235, 250),
    scale: float | None = None,
) -> None:
    """Dibuja una letra grande en la esquina superior derecha."""
    height, width = frame.shape[:2]
    color_bgr = hud_color(color)
    rendered = str(text)
    if not rendered:
        return
    if scale is None:
        scale = 4.2 if len(rendered) == 1 else 3.0
    thickness = 8 if scale >= 3.5 else 6
    (text_width, text_height), _ = cv2.getTextSize(
        rendered, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x = max(12, width - text_width - 30)
    y = max(text_height + 24, 160)
    cv2.putText(frame, rendered, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (8, 16, 28), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, rendered, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color_bgr, thickness, cv2.LINE_AA)


def alphabet_strip(
    frame: np.ndarray,
    current: str | None = None,
    available: Iterable[str] | None = None,
    letters: Sequence[str] = ALL_LETTERS,
) -> None:
    """Dibuja el abecedario en la parte inferior y resalta la letra actual.

    La fuente de OpenCV no incluye caracteres especiales; las etiquetas se
    convierten con ``letter_hud`` antes de dibujarse.
    """
    if not letters:
        return
    height, width = frame.shape[:2]
    margin = 10
    count = len(letters)
    box_width = max(17, min(34, (width - 2 * margin) // count))
    box_height = 28
    total_width = box_width * count
    x0 = max(0, (width - total_width) // 2)
    y0 = max(0, height - box_height - 10)
    available_set = {normalize_label(value) for value in available} if available is not None else None
    current_label = normalize_label(current) if current else None

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 5, y0 - 5), (x0 + total_width + 5, y0 + box_height + 5),
                  (10, 20, 34), -1)
    blended = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
    frame[:] = blended

    for index, letter in enumerate(letters):
        left = x0 + index * box_width
        right = left + box_width - 2
        top = y0
        bottom = y0 + box_height
        label = normalize_label(letter)
        is_available = available_set is None or label in available_set
        if label == current_label:
            fill = (40, 195, 255)
            text_color = (8, 18, 30)
        elif is_available:
            fill = (22, 52, 72)
            text_color = (225, 240, 255)
        else:
            fill = (18, 27, 40)
            text_color = (80, 95, 115)
        cv2.rectangle(frame, (left, top), (right, bottom), fill, -1)
        cv2.rectangle(frame, (left, top), (right, bottom), (45, 70, 95), 1)
        text = letter_hud(label)
        font_scale = 0.42 if len(text) <= 2 else 0.34
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.putText(
            frame,
            text,
            (left + (box_width - text_w) // 2, top + (box_height + text_h) // 2 - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )
