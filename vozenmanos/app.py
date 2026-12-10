"""Interfaz de escritorio: escribe tu nombre con el abecedario LSM.

Tres experiencias en una ventana:

- **Escribir**: deletrea libremente o acepta un reto con un nombre objetivo.
- **Practicar**: muestra una letra, valida la seña y lleva puntaje/racha.
- **Progreso**: muestra qué letras ya tienen muestras y cuáles faltan.

La cámara, el filtro de estabilidad y la voz se comparten con la CLI. El
renderizado del vídeo se optimiza para mantener la interfaz fluida: la captura,
la detección y la clasificación corren en hilos aparte; el hilo de Tk solo pinta
el último resultado listo. El HUD usa capas cacheadas y se dibuja sobre el
fotograma ya escalado.
"""
from __future__ import annotations

import argparse
import os
import random
import threading
import time
import tkinter as tk
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import __version__
from .config import ALPHABET_IMAGE, TRANSCRIPTS_DIR
from .dataset import load_dataset, summarize
from .letters import (
    ALL_LETTERS,
    DYNAMIC_LETTERS,
    available_letters,
    letter_hint,
    letter_name,
    letter_tip,
    normalize_label,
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
    pretty_label,
)
from .speech import SpeechWorker
from .spelling import LetterTyper, NameGame, PracticeGame, normalize_name
from .vision import VideoClock, camera, draw, features, landmarker, process_frame

# Paleta de la interfaz
BG = "#060D18"
PANEL = "#0C1727"
PANEL_ALT = "#132238"
CARD = "#08111F"
BORDER = "#20334A"
HOVER = "#1B2E47"
VIDEO_BG = "#03070D"
CYAN = "#42E2F2"
CYAN_DARK = "#0E7286"
GREEN = "#46E0A6"
GREEN_DARK = "#14795B"
AMBER = "#F7BC6B"
AMBER_DARK = "#6E4E1E"
WHITE = "#EEF5FF"
MUTED = "#8FA4BC"
DIM = "#5F748D"
RED = "#FF8090"
PURPLE = "#B49CFF"

# Colores RGB para el HUD que se dibuja con Pillow.
WHITE_RGB = (238, 245, 255)
MUTED_RGB = (143, 164, 188)
DIM_RGB = (95, 116, 141)
CYAN_RGB = (66, 226, 242)
GREEN_RGB = (70, 224, 166)
AMBER_RGB = (247, 188, 107)
RED_RGB = (255, 128, 144)
DARK_RGB = (8, 17, 31)


def _rgb(color: str | Sequence[int] | None) -> tuple[int, int, int]:
    """Convierte un color de la interfaz a RGB para Pillow."""
    if color is None:
        return WHITE_RGB
    if isinstance(color, str):
        value = color.strip().lstrip("#")
        if len(value) == 6:
            try:
                return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))
            except ValueError:
                pass
        return WHITE_RGB
    try:
        values = [int(channel) for channel in color]
    except (TypeError, ValueError):
        return WHITE_RGB
    return tuple(values[:3]) if len(values) >= 3 else WHITE_RGB


@lru_cache(maxsize=64)
def _font(size: int, weight: str = "normal") -> ImageFont.FreeTypeFont:
    """Carga una fuente del sistema con caché; nunca rompe el renderizado."""
    size = max(7, int(size))
    windows_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = {
        "bold": ("segoeuib.ttf", "seguisb.ttf", "arialbd.ttf"),
        "semibold": ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"),
        "normal": ("segoeui.ttf", "arial.ttf"),
    }.get(weight, ("segoeui.ttf", "arial.ttf"))
    for name in candidates:
        path = windows_dir / name
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    for name in ("DejaVuSans-Bold.ttf" if weight != "normal" else "DejaVuSans.ttf",
                 "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow antiguo sin tamaño para la fuente por defecto
        return ImageFont.load_default()


def _ellipsize(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> str:
    """Recorta un texto con puntos suspensivos si no cabe en ``max_width``."""
    if not text or max_width <= 0:
        return ""
    if font.getlength(text) <= max_width:
        return text
    ellipsis = "…"
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if font.getlength(text[:middle] + ellipsis) <= max_width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + ellipsis


@lru_cache(maxsize=128)
def _fit_text(text: str, size: int, weight: str, max_width: int) -> str:
    """Recorta texto con caché: el HUD repite las mismas cadenas cada frame."""
    return _ellipsize(text, _font(size, weight), max_width)


@lru_cache(maxsize=16)
def _gradient_alpha(size: int, from_top: bool) -> np.ndarray:
    """Rampa del degradado del HUD, calculada una sola vez por altura."""
    if from_top:
        return np.linspace(0.86, 0.02, size, dtype=np.float32)[:, None, None]
    return np.linspace(0.02, 0.88, size, dtype=np.float32)[:, None, None]


_DARK_RGB = np.array((22, 13, 7), dtype=np.float32)


class CameraGrabber(threading.Thread):
    """Lee la cámara en segundo plano y deja disponible el último fotograma.

    Separar la lectura (que bloquea ~33 ms por frame) del procesamiento permite
    que la detección y el renderizado ocurran mientras la cámara prepara el
    siguiente fotograma. Si la interfaz se retrasa, se descartan frames viejos:
    siempre se trabaja con la imagen más reciente.
    """

    def __init__(self, capture: cv2.VideoCapture):
        super().__init__(name="vozenmanos-camera", daemon=True)
        self.cap = capture
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._error: Exception | None = None
        self._stop_event = threading.Event()
        self._paused_event = threading.Event()

    def run(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._paused_event.is_set():
                    self._stop_event.wait(0.05)
                    continue
                ok, frame = self.cap.read()
                if not ok:
                    if not self._stop_event.is_set():
                        raise RuntimeError("No se pudo leer un fotograma de la cámara")
                    break
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
        except Exception as exc:  # se informa desde el hilo principal
            with self._lock:
                self._error = exc
        finally:
            try:
                self.cap.release()
            except Exception:
                pass

    def latest(self) -> tuple[np.ndarray | None, int, Exception | None]:
        with self._lock:
            return self._frame, self._frame_id, self._error

    def pause(self) -> None:
        self._paused_event.set()

    def resume(self) -> None:
        self._paused_event.clear()

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=1.5)


class InferenceWorker(threading.Thread):
    """MediaPipe + clasificación fuera del hilo de Tkinter.

    ``detect_for_video`` puede tardar decenas de milisegundos cuando la cámara
    busca una mano. Si ese trabajo se hace en el hilo principal, Tk no puede
    refrescar el lienzo y el contador de FPS cae de golpe. Este hilo entrega un
    único resultado "el más reciente": si la interfaz se retrasa, se descarta el
    resultado viejo en lugar de acumular trabajo atrasado.
    """

    def __init__(self, app: VozEnManosApp):
        super().__init__(name="vozenmanos-inference", daemon=True)
        self.app = app
        self._lock = threading.Lock()
        self._grabber: CameraGrabber | None = None
        self._result: tuple | None = None
        self._stop_event = threading.Event()
        self._reset_event = threading.Event()
        self._clock = VideoClock()
        self._last_frame_id = -1
        self._last_prediction = 0.0
        self._predicted_label: str | None = None
        self._predicted_score = 0.0

    def set_grabber(self, grabber: CameraGrabber | None) -> None:
        with self._lock:
            self._grabber = grabber

    def request_reset(self) -> None:
        self._reset_event.set()

    def poll(self) -> tuple | None:
        """Toma el último resultado listo; nunca devuelve uno viejo dos veces."""
        with self._lock:
            result = self._result
            self._result = None
            return result

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=1.5)

    def _publish(self, result: tuple) -> None:
        with self._lock:
            self._result = result

    def _reset_state(self) -> None:
        app = self.app
        self._last_frame_id = -1
        self._last_prediction = 0.0
        self._predicted_label = None
        self._predicted_score = 0.0
        if app.smoothed is not None:
            app.smoothed.reset()
        app.typer.reset()

    def run(self) -> None:
        while not self._stop_event.is_set():
            if self._reset_event.is_set():
                self._reset_event.clear()
                self._reset_state()
            with self._lock:
                grabber = self._grabber
            if grabber is None:
                self._stop_event.wait(0.02)
                continue
            frame, frame_id, error = grabber.latest()
            if error is not None:
                self._publish(("error", error))
                return
            if frame is None or frame_id == self._last_frame_id:
                self._stop_event.wait(0.002)
                continue
            self._last_frame_id = frame_id
            try:
                result = self._process(frame, time.monotonic())
            except Exception as exc:  # se informa desde el hilo principal
                self._publish(("error", exc))
                return
            self._publish(result)

    def _process(self, frame: np.ndarray, now: float) -> tuple:
        """Detecta la mano en este frame: nunca reutiliza landmarks viejos."""
        app = self.app
        mirror, detect_result = process_frame(
            app.detector, frame, self._clock, max_width=app._DETECT_WIDTH
        )
        vector = features(detect_result)
        smoothed = app.smoothed
        if vector is not None and smoothed is not None:
            if now - self._last_prediction >= app._PREDICT_INTERVAL:
                label, score, _ = smoothed.predict(vector)
                self._last_prediction = now
                self._predicted_label = label
                self._predicted_score = score
            else:
                label, score = self._predicted_label, self._predicted_score
        else:
            label, score = None, 0.0
            self._last_prediction = 0.0
            self._predicted_label = None
            self._predicted_score = 0.0
            if smoothed is not None:
                smoothed.reset()

        commit, state = app.typer.update(label, score, vector is not None, now)
        # StabilityFilter reutiliza su objeto de estado: se copia para que el
        # hilo de Tk no lea valores que el worker ya está modificando.
        return (
            "frame",
            mirror,
            detect_result,
            label,
            score,
            replace(state),
            commit,
            now,
        )


class Celebration(ctk.CTkToplevel):
    """Ventana breve de celebración con confeti dibujado en un Canvas."""

    def __init__(self, master, title: str, subtitle: str, accent: str = CYAN):
        super().__init__(master)
        self._closed = False
        self.overrideredirect(True)
        try:
            self.attributes("-topmost", True)
        except Exception:
            pass
        self.configure(fg_color=BG)
        width, height = 520, 310
        master.update_idletasks()
        x = master.winfo_rootx() + max(0, (master.winfo_width() - width) // 2)
        y = master.winfo_rooty() + max(0, (master.winfo_height() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.canvas = tk.Canvas(self, width=width, height=height, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_rectangle(3, 3, width - 3, height - 3, outline=accent, width=2)
        self.canvas.create_text(width // 2, 58, text=title, fill=accent,
                                font=("Segoe UI", 18, "bold"))
        self.canvas.create_text(width // 2, 140, text=subtitle, fill=WHITE,
                                font=("Segoe UI", 40, "bold"))
        self.canvas.create_text(width // 2, 206, text="★   ★   ★", fill=AMBER,
                                font=("Segoe UI", 22, "bold"))
        self.canvas.create_text(width // 2, 258, text="¡Sigue practicando!", fill=MUTED,
                                font=("Segoe UI", 13))
        self.particles = [
            {
                "x": random.randint(10, width - 10),
                "y": random.randint(-140, 0),
                "vx": random.uniform(-1.2, 1.2),
                "vy": random.uniform(2.0, 5.0),
                "size": random.randint(4, 9),
                "color": random.choice([CYAN, GREEN, AMBER, PURPLE, WHITE]),
            }
            for _ in range(70)
        ]
        self.after(30, self._animate)
        self.after(2800, self._close)
        self.lift()

    def _animate(self) -> None:
        if self._closed or not self.winfo_exists():
            return
        self.canvas.delete("confetti")
        height = self.canvas.winfo_height() or 310
        for particle in self.particles:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            if particle["y"] > height + 10:
                particle["y"] = random.randint(-40, -5)
                particle["x"] = random.randint(10, 510)
            x, y, size = particle["x"], particle["y"], particle["size"]
            self.canvas.create_rectangle(x, y, x + size, y + size,
                                         fill=particle["color"], outline="",
                                         tags="confetti")
        self.after(40, self._animate)

    def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.destroy()
        except Exception:
            pass


class VozEnManosApp(ctk.CTk):
    # CTk 6.x procesa callbacks after() dentro de su update() inicial de
    # mainloop. Con la manipulación del título activa, el arranque de cámara
    # puede quedar atrapado en esa fase. Desactivarla mantiene el tema oscuro
    # de los widgets y evita bloquear el bucle principal.
    _deactivate_windows_window_header_manipulation = True

    # La cámara entrega ~30 fps. El worker detecta y clasifica; el hilo de Tk
    # solo consulta el último resultado listo y dibuja. Consultar cada 8 ms evita
    # un bucle de sondeo a 500 Hz y deja tiempo al resto de la interfaz.
    _PREDICT_INTERVAL = 0.06
    _RESULT_POLL_MS = 8
    _LIVE_REFRESH_INTERVAL = 0.1
    _FPS_REFRESH_INTERVAL = 0.8
    _DETECT_WIDTH = 640

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.title(f"VozEnManos AI | Abecedario LSM | v{__version__}")
        self.configure(fg_color=BG)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self._widget_scale = max(0.8, ctk.ScalingTracker.get_widget_scaling(self))
        self._apply_window_geometry()

        self.model_path = Path(args.modelo)
        self.predictor: GesturePredictor | None = None
        self.smoothed: SmoothedPredictor | None = None
        self.available_letters: list[str] = []
        self.cap = None
        self.detector = None
        self._grabber: CameraGrabber | None = None
        self._processor: InferenceWorker | None = None
        self._loop_job = None
        self._resize_job = None
        self.running = False
        self.closed = False
        self.fps = 0.0
        self.frame_index = 0
        self.fps_start = time.monotonic()
        self._last_live_refresh = 0.0
        self._last_fps_refresh = 0.0
        self._last_score_value = -1.0
        self._last_hold_value = -1.0
        self.toast_job = None
        self.model_status_text = "MODELO: pendiente  •  Una mano  •  Letras estáticas"
        self._video_box = (760, 430)
        self._video_aspect = 16 / 9
        self._video_item = None
        self._video_message_item = None
        self._image_handle = None
        self._alphabet_cache = None
        self.current_label: str | None = None
        self.current_score = 0.0
        self.current_state = None
        self.hud_feedback = ""
        self.hud_feedback_until = 0.0
        self.hud_feedback_color = WHITE
        self.celebrated = False
        self.dataset_summary = None
        self.letter_counts: dict[str, int] = {letter: 0 for letter in ALL_LETTERS}
        self.letter_buttons: dict[str, ctk.CTkButton] = {}
        self.last_practice_feedback = ""
        self._wrap_labels: list[ctk.CTkLabel] = []
        self._wrap_job = None
        self._sidebar_width = 500
        self._letter_columns = 6

        self.filter = StabilityFilter(args.umbral, args.estabilidad, args.gracia)
        self.typer = LetterTyper(self.filter, args.gracia)
        self.name_game = NameGame(available=set())
        self.practice_game = PracticeGame([])
        self.mode = "write"
        self.voice = SpeechWorker()
        self.autovoice = tk.BooleanVar(value=True)
        self.show_guide = tk.BooleanVar(value=True)
        self.target_var = tk.StringVar()

        self._create_ui()
        self._bind_shortcuts()
        self._refresh_name_ui()
        self._refresh_practice_ui()
        self._load_dataset_state()
        if getattr(args, "practicar", False):
            self.mode = "practice"
            self.tabs.set("Practicar")
        self.bind("<Configure>", self._on_window_configure)
        self.after(80, self._initial_layout)
        self.after(150, self.start_camera)

    # ------------------------------------------------------------- ventana
    def _apply_window_geometry(self) -> None:
        """Abre una ventana grande pero siempre dentro de la pantalla.

        CustomTkinter escala el tamaño de la ventana según el DPI. En pantallas
        pequeñas con escalado de Windows esa multiplicación puede hacer que la
        ventana exceda el escritorio y recorte la barra lateral. El escalado de
        ventana se fija en 1.0 (ver ``main``) y aquí se calcula el tamaño real.
        """
        screen_w = max(800, self.winfo_screenwidth())
        screen_h = max(600, self.winfo_screenheight())
        scale = self._widget_scale
        width = min(int(1380 * scale), max(900, screen_w - int(48 * scale)))
        height = min(int(840 * scale), max(620, screen_h - int(96 * scale)))
        width = min(width, screen_w - 16)
        height = min(height, screen_h - 16)
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2 - int(12 * scale))
        # CustomTkinter vuelve a multiplicar geometry/minsize por el escalado de
        # ventana (DPI). Se dividen para que el resultado final sea en píxeles
        # reales y quepa en el escritorio.
        window_scale = max(0.8, ctk.ScalingTracker.get_window_scaling(self))
        width_units = max(1, int(round(width / window_scale)))
        height_units = max(1, int(round(height / window_scale)))
        x_units = max(0, int(round(x / window_scale)))
        y_units = max(0, int(round(y / window_scale)))
        self.geometry(f"{width_units}x{height_units}+{x_units}+{y_units}")
        min_width = min(int(900 * scale), width)
        min_height = min(int(600 * scale), height)
        self.minsize(
            max(1, int(round(min_width / window_scale))),
            max(1, int(round(min_height / window_scale))),
        )

    def _initial_layout(self) -> None:
        self.update_idletasks()
        self._apply_responsive_layout()

    def _on_window_configure(self, event) -> None:
        if event.widget is not self or self.closed:
            return
        self._schedule_responsive_layout()

    def _schedule_responsive_layout(self) -> None:
        if self._resize_job is not None:
            return
        self._resize_job = self.after(40, self._apply_responsive_layout)

    def _apply_responsive_layout(self) -> None:
        """Adapta barra lateral, textos y rejilla del abecedario al ancho."""
        self._resize_job = None
        if self.closed:
            return
        width = max(1, self.winfo_width())
        scale = self._widget_scale
        sidebar_min = int(368 * scale)
        sidebar_max = int(448 * scale)
        sidebar = int(max(sidebar_min, min(sidebar_max, width * 0.34)))
        self._sidebar_width = sidebar
        self.grid_columnconfigure(1, weight=0, minsize=sidebar)
        self._layout_video_stage()
        self._schedule_wrap_refresh()
        content = max(220, int(sidebar / scale) - 34)
        columns = int(max(5, min(8, content // 46)))
        if columns != self._letter_columns and self.letter_buttons:
            self._regrid_letter_buttons(columns)
        if width < int(1080 * scale):
            self.shortcuts_label.grid_remove()
        else:
            self.shortcuts_label.grid()

    def _schedule_wrap_refresh(self) -> None:
        """Recalcula el ancho de los textos tras estabilizarse la geometría."""
        if self._wrap_job is not None:
            return
        self._wrap_job = self.after(30, self._refresh_wrap_lengths)

    def _refresh_wrap_lengths(self) -> None:
        self._wrap_job = None
        if self.closed:
            return
        self._layout_video_stage()
        scale = max(0.8, self._widget_scale)
        for label in self._wrap_labels:
            try:
                parent_width = label.master.winfo_width()
                if parent_width < 60:
                    continue
                # CTk multiplica wraplength por el escalado del widget. Se usa
                # el ancho real de la tarjeta para que el texto se ajuste y no
                # quede recortado en ventanas pequeñas.
                wrap = max(80, int((parent_width - 4) / scale))
                if int(label.cget("wraplength")) != wrap:
                    label.configure(wraplength=wrap)
            except tk.TclError:
                continue

    def _register_wrap(self, label: ctk.CTkLabel) -> ctk.CTkLabel:
        self._wrap_labels.append(label)
        return label

    def _bind_shortcuts(self) -> None:
        self.bind("<Escape>", lambda _event: self.on_close())
        self.bind("<space>", self._on_space)
        self.bind("<Control-z>", self._on_shortcut(self.undo_text))
        self.bind("<Control-l>", self._on_shortcut(self.clear_text))
        self.bind("<Control-Return>", self._on_shortcut(self.speak_text))
        self.bind("<F11>", self._toggle_fullscreen)

    @staticmethod
    def _typing() -> bool:
        focus = tk._default_root.focus_get() if tk._default_root is not None else None
        return isinstance(focus, (tk.Entry, tk.Text))

    def _on_space(self, _event=None):
        if self._typing():
            return None
        self.toggle_camera()
        return "break"

    def _on_shortcut(self, action):
        def handler(_event=None):
            if self._typing():
                return None
            action()
            return "break"
        return handler

    def _toggle_fullscreen(self, _event=None):
        if self.closed:
            return "break"
        try:
            fullscreen = bool(self.attributes("-fullscreen"))
            self.attributes("-fullscreen", not fullscreen)
        except tk.TclError:
            pass
        self._schedule_responsive_layout()
        return "break"

    # ---------------------------------------------------------------- UI
    def _pill(self, parent, text: str, color: str = MUTED) -> ctk.CTkLabel:
        return ctk.CTkLabel(
            parent, text=f"  {text}  ", text_color=color, fg_color=PANEL_ALT,
            corner_radius=9, height=24, font=("Segoe UI", 9, "bold"),
        )

    def _card(self, parent, title: str, accent: str = CYAN) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=PANEL_ALT, corner_radius=14,
                            border_width=1, border_color=BORDER)
        card.pack(fill="x", padx=3, pady=(2, 8))
        header = ctk.CTkFrame(card, fg_color="transparent")
        header.pack(fill="x", padx=13, pady=(10, 4))
        ctk.CTkFrame(header, width=3, height=12, fg_color=accent,
                     corner_radius=2).pack(side="left", padx=(0, 7))
        ctk.CTkLabel(
            header, text=title, text_color=MUTED, font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=13, pady=(0, 11))
        return body

    def _create_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0, minsize=self._sidebar_width)
        self.grid_rowconfigure(1, weight=1)

        # ------------------------------------------------ cabecera
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=22, pady=(14, 2))
        header.grid_columnconfigure(0, weight=1)
        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            brand, text="●", text_color=CYAN, font=("Segoe UI", 20, "bold"),
        ).grid(row=0, column=0, rowspan=2, sticky="nw", padx=(0, 7))
        ctk.CTkLabel(
            brand, text="VOZENMANOS AI", text_color=CYAN,
            font=("Segoe UI", 22, "bold"),
        ).grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(
            brand, text="ABECEDARIO LSM  ·  ESCRIBE TU NOMBRE CON LAS MANOS",
            text_color=MUTED, font=("Segoe UI", 9, "bold"),
        ).grid(row=1, column=1, sticky="w", pady=(0, 1))

        meta = ctk.CTkFrame(header, fg_color="transparent")
        meta.grid(row=0, column=1, sticky="e")
        self._pill(meta, f"v{__version__}", MUTED).pack(side="left", padx=3)
        self._pill(meta, "MODO JUEGO", AMBER).pack(side="left", padx=3)
        self._pill(meta, "IA LOCAL", GREEN).pack(side="left", padx=(3, 0))

        # ------------------------------------------------ cámara
        left = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=18,
                            border_width=1, border_color=BORDER)
        left.grid(row=1, column=0, sticky="nsew", padx=(22, 6), pady=(6, 8))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        self.left_panel = left

        cam_header = ctk.CTkFrame(left, fg_color="transparent")
        cam_header.grid(row=0, column=0, sticky="ew", padx=18, pady=(13, 6))
        cam_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            cam_header, text="CÁMARA EN TIEMPO REAL", text_color=WHITE,
            font=("Segoe UI", 13, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.cam_hint = ctk.CTkLabel(
            cam_header, text="Mantén la seña para confirmarla",
            text_color=MUTED, font=("Segoe UI", 9),
        )
        self.cam_hint.grid(row=0, column=1, sticky="e")

        holder = ctk.CTkFrame(left, fg_color="transparent")
        holder.grid(row=1, column=0, sticky="nsew", padx=13, pady=(0, 5))
        holder.grid_columnconfigure(0, weight=1)
        holder.grid_rowconfigure(0, weight=1)
        self.video_holder = holder
        # El vídeo conserva su proporción y se centra: así no aparecen franjas
        # negras enormes cuando la ventana es baja.
        self.video_stage = ctk.CTkFrame(holder, fg_color=VIDEO_BG, corner_radius=13)
        self.video_stage.place(relx=0.5, rely=0.5, anchor="center", relwidth=1, relheight=1)
        holder.bind("<Configure>", lambda _event: self._layout_video_stage(), add="+")
        self.video_canvas = tk.Canvas(
            self.video_stage, bg=VIDEO_BG, highlightthickness=0, bd=0,
            width=1, height=1, cursor="hand2",
        )
        self.video_canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self._video_message_item = self.video_canvas.create_text(
            0, 0, text="Iniciando cámara…", fill=MUTED,
            font=("Segoe UI", 15), justify="center",
        )
        self.video_canvas.bind("<Configure>", self._video_resized)
        self.video_canvas.bind("<Double-Button-1>", lambda _event: self.toggle_camera())

        footer = ctk.CTkFrame(left, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=17, pady=(4, 11))
        footer.grid_columnconfigure(0, weight=1)
        self.camera_state = ctk.CTkLabel(
            footer, text="● Preparando dispositivo", text_color=AMBER,
            font=("Segoe UI", 10, "bold"),
        )
        self.camera_state.grid(row=0, column=0, sticky="w")
        self.fps_label = ctk.CTkLabel(
            footer, text="FPS --", text_color=MUTED, font=("Segoe UI", 10, "bold"),
        )
        self.fps_label.grid(row=0, column=1, sticky="e")

        # ------------------------------------------------ panel de pestañas
        self.tabs = ctk.CTkTabview(
            self, fg_color=PANEL, corner_radius=18, border_width=1,
            border_color=BORDER,
            segmented_button_selected_color=CYAN_DARK,
            segmented_button_selected_hover_color="#128AA0",
            segmented_button_unselected_color=PANEL_ALT,
            segmented_button_unselected_hover_color=HOVER,
            segmented_button_font=("Segoe UI", 11, "bold"),
            text_color=WHITE,
            command=self._on_tab_change,
        )
        self.tabs.grid(row=1, column=1, sticky="nsew", padx=(6, 22), pady=(6, 8))
        for name in ("Escribir", "Practicar", "Progreso"):
            self.tabs.add(name)
        self._build_write_tab(self.tabs.tab("Escribir"))
        self._build_practice_tab(self.tabs.tab("Practicar"))
        self._build_progress_tab(self.tabs.tab("Progreso"))

        # ------------------------------------------------ barra de estado
        status = ctk.CTkFrame(self, fg_color="transparent")
        status.grid(row=2, column=0, columnspan=2, sticky="ew", padx=24, pady=(0, 10))
        status.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            status, text="●", text_color=GREEN, font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.bottom_status = ctk.CTkLabel(
            status, text=self.model_status_text, text_color=MUTED,
            font=("Segoe UI", 9), anchor="w",
        )
        self.bottom_status.grid(row=0, column=1, sticky="ew")
        self.shortcuts_label = ctk.CTkLabel(
            status, text="Espacio: pausa  ·  Ctrl+Z: borrar  ·  F11: pantalla completa",
            text_color=DIM, font=("Segoe UI", 9), anchor="e",
        )
        self.shortcuts_label.grid(row=0, column=2, sticky="e")

    def _scrollable(self, tab) -> ctk.CTkScrollableFrame:
        frame = ctk.CTkScrollableFrame(
            tab, fg_color="transparent", width=1, height=1,
            scrollbar_button_color=BORDER,
            scrollbar_button_hover_color="#2C4765",
        )
        frame.pack(fill="both", expand=True, padx=1, pady=1)
        try:
            frame._scrollbar.configure(width=9)
        except Exception:
            pass
        return frame

    def _on_tab_change(self) -> None:
        selected = self.tabs.get()
        if selected == "Escribir":
            self.mode = "write"
        elif selected == "Practicar":
            self.mode = "practice"
            if hasattr(self, "practice_feedback_label"):
                if not self.practice_game.available:
                    self.last_practice_feedback = (
                        "Aún no hay letras entrenadas. Recolecta muestras y entrena un modelo."
                    )
                self._refresh_practice_ui()

    def _build_write_tab(self, tab) -> None:
        body = self._scrollable(tab)

        target = self._card(body, "RETO DE NOMBRE")
        target.grid_columnconfigure(0, weight=3, uniform="target")
        target.grid_columnconfigure(1, weight=2, uniform="target")
        self.target_entry = ctk.CTkEntry(
            target, textvariable=self.target_var, height=36, width=1,
            placeholder_text="Escribe un nombre: ANA, JOSE, MARIA…",
            fg_color=CARD, border_color=BORDER, text_color=WHITE,
            placeholder_text_color=DIM, font=("Segoe UI", 11),
        )
        self.target_entry.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 7))
        ctk.CTkButton(
            target, text="▶  Comenzar reto", command=self._start_target,
            fg_color=CYAN_DARK, hover_color="#128AA0", height=34, width=1,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=1, column=0, sticky="ew", padx=(0, 3))
        ctk.CTkButton(
            target, text="Modo libre", command=self._start_free,
            fg_color=PANEL, hover_color=HOVER, height=34, width=1,
            border_width=1, border_color=BORDER, font=("Segoe UI", 10),
        ).grid(row=1, column=1, sticky="ew", padx=(3, 0))
        self.target_info = self._register_wrap(ctk.CTkLabel(
            target, text="Escribe tu nombre o elige un reto. La app te dirá qué letra sigue.",
            text_color=MUTED, font=("Segoe UI", 9), justify="left", wraplength=320,
        ))
        self.target_info.grid(row=2, column=0, columnspan=2, sticky="w", pady=(7, 0))

        name_card = self._card(body, "TU NOMBRE", GREEN)
        self.spelled_label = self._register_wrap(ctk.CTkLabel(
            name_card, text="—", text_color=DIM, font=("Segoe UI", 32, "bold"),
            anchor="w", wraplength=320, justify="left",
        ))
        self.spelled_label.pack(anchor="w", fill="x")
        self.target_progress = ctk.CTkProgressBar(
            name_card, height=8, fg_color=CARD, progress_color=GREEN,
            corner_radius=4,
        )
        self.target_progress.pack(fill="x", pady=(9, 4))
        self.target_progress.set(0)
        self.expected_label = ctk.CTkLabel(
            name_card, text="Siguiente: —", text_color=MUTED,
            font=("Segoe UI", 10), anchor="w",
        )
        self.expected_label.pack(anchor="w")

        actions = ctk.CTkFrame(name_card, fg_color="transparent")
        actions.pack(fill="x", pady=(10, 0))
        for index in range(4):
            actions.grid_columnconfigure(index, weight=1, uniform="action")
        action_specs = (
            ("↶ Borrar", self.undo_text),
            ("⌫ Limpiar", self.clear_text),
            ("🔊 Hablar", self.speak_text),
            ("⧉ Copiar", self.copy_text),
        )
        action_buttons = []
        for index, (text, command) in enumerate(action_specs):
            button = ctk.CTkButton(
                actions, text=text, command=command, fg_color=PANEL,
                hover_color=HOVER, height=32, width=1,
                border_width=1, border_color=BORDER,
                font=("Segoe UI", 9),
            )
            button.grid(row=0, column=index, sticky="ew",
                        padx=(0 if index == 0 else 2, 0 if index == 3 else 2))
            action_buttons.append(button)
        self.undo_btn, self.clear_btn, self.speak_btn, self.copy_btn = action_buttons
        ctk.CTkButton(
            name_card, text="★  ¡Listo! Celebrar nombre", command=self.finish_free,
            fg_color=GREEN_DARK, hover_color="#1A9672", height=36,
            font=("Segoe UI", 11, "bold"),
        ).pack(fill="x", pady=(8, 0))

        live = self._card(body, "DETECCIÓN EN VIVO", PURPLE)
        live.grid_columnconfigure(0, weight=1)
        top = ctk.CTkFrame(live, fg_color="transparent")
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        top.grid_columnconfigure(1, weight=1)
        self.letter_label = ctk.CTkLabel(
            top, text="—", text_color=DIM, font=("Segoe UI", 40, "bold"),
            width=58, anchor="w",
        )
        self.letter_label.grid(row=0, column=0, sticky="w")
        live_meta = ctk.CTkFrame(top, fg_color="transparent")
        live_meta.grid(row=0, column=1, sticky="e")
        self.live_status = ctk.CTkLabel(
            live_meta, text="○ Esperando una mano", text_color=AMBER,
            font=("Segoe UI", 10, "bold"), anchor="e",
        )
        self.live_status.pack(anchor="e")
        self.score_label = ctk.CTkLabel(
            live_meta, text="Confianza: --", text_color=MUTED,
            font=("Segoe UI", 9), anchor="e",
        )
        self.score_label.pack(anchor="e")
        self.score_bar = ctk.CTkProgressBar(
            live, height=7, fg_color=CARD, progress_color=CYAN, corner_radius=3,
        )
        self.score_bar.grid(row=1, column=0, sticky="ew", pady=(7, 2))
        self.score_bar.set(0)
        self.hold_bar = ctk.CTkProgressBar(
            live, height=7, fg_color=CARD, progress_color=GREEN, corner_radius=3,
        )
        self.hold_bar.grid(row=2, column=0, sticky="ew", pady=(0, 0))
        self.hold_bar.set(0)
        self.hold_label = ctk.CTkLabel(
            live, text=f"Retención: 0.00 / {self.args.estabilidad:.2f} s",
            text_color=MUTED, font=("Segoe UI", 9), anchor="w",
        )
        self.hold_label.grid(row=3, column=0, sticky="w", pady=(3, 0))

        options = self._card(body, "OPCIONES")
        ctk.CTkSwitch(
            options, text="Pronunciar letras y nombres", variable=self.autovoice,
            progress_color=GREEN, button_color=WHITE, text_color=WHITE,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 5))
        ctk.CTkSwitch(
            options, text="Mostrar guía sobre la cámara", variable=self.show_guide,
            progress_color=CYAN, button_color=WHITE, text_color=WHITE,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 7))
        self.toggle_btn = ctk.CTkButton(
            options, text="Pausar cámara", command=self.toggle_camera,
            fg_color=CYAN_DARK, hover_color="#128AA0", height=34,
            font=("Segoe UI", 10, "bold"),
        )
        self.toggle_btn.pack(fill="x")
        self._register_wrap(ctk.CTkLabel(
            options,
            text=(
                "Para repetir una letra (ANA), suelta la mano o pasa por NEUTRO.\n"
                "Doble clic en la cámara también pausa o reanuda."
            ),
            text_color=MUTED, justify="left", font=("Segoe UI", 9),
            wraplength=320,
        )).pack(anchor="w", pady=(7, 0))

    def _build_practice_tab(self, tab) -> None:
        body = self._scrollable(tab)

        target = self._card(body, "LETRA OBJETIVO", GREEN)
        self.practice_letter_label = ctk.CTkLabel(
            target, text="—", text_color=GREEN, font=("Segoe UI", 58, "bold")
        )
        self.practice_letter_label.pack(anchor="center", pady=(1, 0))
        self.practice_name_label = ctk.CTkLabel(
            target, text="", text_color=WHITE, font=("Segoe UI", 14, "bold")
        )
        self.practice_name_label.pack(anchor="center")
        self.practice_hint_label = self._register_wrap(ctk.CTkLabel(
            target, text="", text_color=WHITE, font=("Segoe UI", 11),
            wraplength=320, justify="center",
        ))
        self.practice_hint_label.pack(anchor="center", pady=(6, 2))
        self.practice_tip_label = self._register_wrap(ctk.CTkLabel(
            target, text="", text_color=MUTED, font=("Segoe UI", 9),
            wraplength=320, justify="center",
        ))
        self.practice_tip_label.pack(anchor="center")
        buttons = ctk.CTkFrame(target, fg_color="transparent")
        buttons.pack(fill="x", pady=(10, 0))
        buttons.grid_columnconfigure(0, weight=1, uniform="practice")
        buttons.grid_columnconfigure(1, weight=1, uniform="practice")
        ctk.CTkButton(
            buttons, text="Siguiente letra  →", command=self.practice_next,
            fg_color=GREEN_DARK, hover_color="#1A9672", height=36, width=1,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=0, column=0, padx=(0, 3), sticky="ew")
        ctk.CTkButton(
            buttons, text="Elegir letra", command=lambda: self.tabs.set("Progreso"),
            fg_color=PANEL, hover_color=HOVER, height=36, width=1,
            border_width=1, border_color=BORDER, font=("Segoe UI", 10),
        ).grid(row=0, column=1, padx=(3, 0), sticky="ew")

        score = self._card(body, "PUNTAJE", AMBER)
        score.grid_columnconfigure(0, weight=1)
        score.grid_columnconfigure(1, weight=1)
        self.practice_score_label = ctk.CTkLabel(
            score, text="Puntos: 0", text_color=CYAN, font=("Segoe UI", 20, "bold")
        )
        self.practice_score_label.grid(row=0, column=0, sticky="w")
        self.practice_streak_label = ctk.CTkLabel(
            score, text="Racha: 0", text_color=AMBER, font=("Segoe UI", 20, "bold")
        )
        self.practice_streak_label.grid(row=0, column=1, sticky="e")
        self.practice_stats_label = self._register_wrap(ctk.CTkLabel(
            score, text="Aciertos: 0 · Errores: 0 · Mejor racha: 0",
            text_color=MUTED, font=("Segoe UI", 10), wraplength=320,
        ))
        self.practice_stats_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 0))
        self.practice_feedback_label = self._register_wrap(ctk.CTkLabel(
            score, text="Haz la letra frente a la cámara.",
            text_color=MUTED, font=("Segoe UI", 10, "bold"),
            wraplength=320, justify="left",
        ))
        self.practice_feedback_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(7, 0))

        help_card = self._card(body, "CÓMO JUGAR", PURPLE)
        self._register_wrap(ctk.CTkLabel(
            help_card,
            text=(
                "1. Mira la letra objetivo y su guía.\n"
                "2. Haz la seña frente a la cámara.\n"
                "3. Mantenla hasta que la barra se complete.\n"
                "4. Aciertas: sumas puntos y avanzas. Fallas: pierdes la racha.\n\n"
                "Las letras con movimiento (J, K, X, Z) son más difíciles en un modelo "
                "estático. Practícalas con paciencia y valida la seña."
            ),
            text_color=MUTED, justify="left", font=("Segoe UI", 9),
            wraplength=320,
        )).pack(anchor="w")

    def _build_progress_tab(self, tab) -> None:
        body = self._scrollable(tab)

        model_card = self._card(body, "MODELO ACTUAL", CYAN)
        self.model_info_label = self._register_wrap(ctk.CTkLabel(
            model_card, text="Cargando modelo…", text_color=WHITE,
            font=("Segoe UI", 10), wraplength=320, justify="left",
        ))
        self.model_info_label.pack(anchor="w")
        self.model_warning_label = self._register_wrap(ctk.CTkLabel(
            model_card, text="", text_color=AMBER, font=("Segoe UI", 9),
            wraplength=320, justify="left",
        ))
        self.model_warning_label.pack(anchor="w", pady=(5, 7))
        ctk.CTkButton(
            model_card, text="↻ Recargar estado", command=self.reload_state,
            fg_color=PANEL, hover_color=HOVER, height=32,
            border_width=1, border_color=BORDER, font=("Segoe UI", 10),
        ).pack(fill="x")

        grid_card = self._card(body, "ABECEDARIO · MUESTRAS POR LETRA", GREEN)
        self.letter_grid = ctk.CTkFrame(grid_card, fg_color="transparent")
        self.letter_grid.pack(fill="x")
        for letter in ALL_LETTERS:
            button = ctk.CTkButton(
                self.letter_grid, text=letter, width=1, height=38,
                fg_color=PANEL, hover_color=HOVER, text_color=WHITE,
                border_width=1, border_color=BORDER,
                font=("Segoe UI", 10, "bold"),
                command=lambda value=letter: self.practice_letter(value),
            )
            self.letter_buttons[letter] = button
        self._regrid_letter_buttons(6)
        self.progress_hint = self._register_wrap(ctk.CTkLabel(
            grid_card,
            text="Verde: 30+ muestras · Ámbar: pocas · Gris: sin muestras. "
                 "Pulsa una letra para practicarla.",
            text_color=MUTED, font=("Segoe UI", 9), wraplength=320, justify="left",
        ))
        self.progress_hint.pack(anchor="w", pady=(6, 0))

        dataset_card = self._card(body, "DATASET", AMBER)
        self.dataset_info_label = self._register_wrap(ctk.CTkLabel(
            dataset_card, text="Sin datos todavía.", text_color=WHITE,
            font=("Segoe UI", 10), wraplength=320, justify="left",
        ))
        self.dataset_info_label.pack(anchor="w")
        self.dataset_warnings = self._register_wrap(ctk.CTkLabel(
            dataset_card, text="", text_color=AMBER, font=("Segoe UI", 9),
            wraplength=320, justify="left",
        ))
        self.dataset_warnings.pack(anchor="w", pady=(5, 0))

        reference = self._card(body, "LÁMINA DE REFERENCIA", PURPLE)
        if ALPHABET_IMAGE.exists():
            try:
                image = Image.open(ALPHABET_IMAGE)
                image.thumbnail((320, 210))
                ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
                label = ctk.CTkLabel(reference, image=ctk_image, text="")
                label.image = ctk_image
                label.pack(anchor="center")
            except Exception:
                ctk.CTkLabel(
                    reference, text="No se pudo abrir la lámina.", text_color=MUTED,
                    font=("Segoe UI", 10),
                ).pack(anchor="w")
        else:
            self._register_wrap(ctk.CTkLabel(
                reference,
                text=(
                    "Guarda la lámina del alfabeto LSM como\n"
                    "data/referencia/abecedario_lsm.png para verla aquí."
                ),
                text_color=MUTED, font=("Segoe UI", 9), justify="left",
                wraplength=320,
            )).pack(anchor="w")

    def _regrid_letter_buttons(self, columns: int) -> None:
        columns = max(4, min(8, int(columns)))
        self._letter_columns = columns
        for column in range(8):
            self.letter_grid.grid_columnconfigure(
                column, weight=1 if column < columns else 0
            )
        for index, letter in enumerate(ALL_LETTERS):
            self.letter_buttons[letter].grid(
                row=index // columns, column=index % columns,
                padx=2, pady=2, sticky="ew",
            )

    # --------------------------------------------------------------- estado
    def _request_recognition_reset(self) -> None:
        """Reinicia filtro y suavizado sin tocarlos desde el hilo de Tk."""
        if self._processor is not None and self._processor.is_alive():
            self._processor.request_reset()
        else:
            self.typer.reset()
            if self.smoothed is not None:
                self.smoothed.reset()

    def _load_model(self) -> bool:
        try:
            self.predictor = GesturePredictor(self.model_path)
            self.smoothed = SmoothedPredictor(self.predictor, window=5)
            self.available_letters = available_letters(self.predictor.classes)
            self.model_status_text = (
                f"MODELO: {self.predictor.short_summary}  •  Letras: "
                f"{', '.join(self.available_letters) if self.available_letters else 'ninguna'}"
            )
            self.bottom_status.configure(text=self.model_status_text)
            self.model_info_label.configure(text=self.predictor.detail_summary)
            if not self.available_letters:
                self.model_warning_label.configure(
                    text="El modelo no contiene letras. Recolecta el abecedario y vuelve a entrenar."
                )
            else:
                missing = [letter for letter in ALL_LETTERS if letter not in self.available_letters]
                self.model_warning_label.configure(
                    text=(
                        "Letras aún no entrenadas: " + ", ".join(missing)
                        if missing else "Abecedario completo entrenado."
                    )
                )
            self.name_game = NameGame(available=set(self.available_letters))
            self.practice_game = PracticeGame(self.available_letters)
            self.celebrated = False
            self._request_recognition_reset()
            self._refresh_name_ui()
            self._refresh_practice_ui()
            self._refresh_letter_grid()
            return True
        except ModelLoadError as exc:
            self.predictor = None
            self.smoothed = None
            self.available_letters = []
            self.model_status_text = "MODELO: no disponible  •  Recolecta letras y entrena"
            self.bottom_status.configure(text=self.model_status_text)
            self.model_info_label.configure(text=str(exc))
            self.model_warning_label.configure(
                text="La cámara puede verse, pero no se reconocerán letras hasta entrenar."
            )
            self.name_game = NameGame(available=set())
            self.practice_game = PracticeGame([])
            self._refresh_practice_ui()
            self._refresh_letter_grid()
            return False
        except Exception as exc:
            self.predictor = None
            self.smoothed = None
            self.available_letters = []
            self.model_status_text = f"MODELO: error ({exc})"
            self.bottom_status.configure(text=self.model_status_text)
            self.model_info_label.configure(text=str(exc))
            self.model_warning_label.configure(text="Revisa el archivo del modelo o vuelve a entrenar.")
            self._refresh_letter_grid()
            return False

    def _load_dataset_state(self) -> None:
        try:
            df = load_dataset()
            summary = summarize(df)
            self.dataset_summary = summary
            counts = summary.letters
            self.letter_counts = {letter: int(counts.get(letter, 0)) for letter in ALL_LETTERS}
            total_letters = sum(self.letter_counts.values())
            letters_with_data = sum(
                1 for letter in ALL_LETTERS if self.letter_counts[letter] > 0
            )
            self.dataset_info_label.configure(
                text=(
                    f"{summary.total} muestras · {total_letters} de letras · "
                    f"{len(summary.people)} persona(s) · {len(summary.sessions)} sesión(es) · "
                    f"{letters_with_data}/{len(ALL_LETTERS)} letras con datos"
                )
            )
            alerts = summary.warnings()
            self.dataset_warnings.configure(
                text=(
                    "\n".join(f"• {alert}" for alert in alerts[:4])
                    if alerts else "Dataset sin avisos críticos."
                )
            )
        except Exception as exc:
            self.dataset_summary = None
            self.letter_counts = {letter: 0 for letter in ALL_LETTERS}
            self.dataset_info_label.configure(text=f"Dataset no disponible: {exc}")
            self.dataset_warnings.configure(text="Recolecta letras con: python 02_recolectar.py --alfabeto")
        self._refresh_letter_grid()

    def _refresh_letter_grid(self) -> None:
        trained = set(self.available_letters)
        for letter, button in self.letter_buttons.items():
            count = self.letter_counts.get(letter, 0)
            if letter in trained and count >= 30:
                color, text_color = GREEN_DARK, WHITE
            elif letter in trained and count > 0:
                color, text_color = AMBER_DARK, WHITE
            elif letter in trained:
                color, text_color = "#24445F", WHITE
            else:
                color, text_color = PANEL, DIM
            suffix = f"{count}" if count else "—"
            button.configure(
                text=f"{letter}\n{suffix}", fg_color=color, text_color=text_color,
                border_color=AMBER if letter in DYNAMIC_LETTERS else BORDER,
                border_width=1,
            )

    def reload_state(self) -> None:
        self._load_dataset_state()
        self._load_model()
        self._toast("Estado recargado.")

    # -------------------------------------------------------------- cámara
    def start_camera(self) -> None:
        if self.closed:
            return
        if self._grabber is not None and self.cap is not None:
            if not self.running:
                self._resume_camera()
            return

        self._load_model()
        capture = None
        detector = None
        try:
            capture = camera(self.args.camara)
            detector = landmarker()
        except Exception as exc:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
            self.running = False
            self.camera_state.configure(text="● Error al iniciar", text_color=RED)
            self._video_message("No se pudo iniciar la cámara", RED)
            self.toggle_btn.configure(text="Reintentar cámara")
            messagebox.showerror("VozEnManos AI", f"Error al iniciar la cámara:\n{exc}")
            return

        self.cap = capture
        self.detector = detector
        self._request_recognition_reset()
        self._grabber = CameraGrabber(capture)
        self._grabber.start()
        self._processor = InferenceWorker(self)
        self._processor.set_grabber(self._grabber)
        self._processor.start()
        self.running = True
        self._last_live_refresh = 0.0
        self._last_score_value = -1.0
        self._last_hold_value = -1.0
        self.fps = 0.0
        self.frame_index = 0
        self.fps_start = time.monotonic()
        self._last_fps_refresh = self.fps_start
        self.camera_state.configure(text="● Cámara activa", text_color=GREEN)
        self.toggle_btn.configure(text="Pausar cámara")
        self._video_message("Iniciando cámara…")
        self._frame_loop()

    def _resume_camera(self) -> None:
        if self._grabber is None:
            self.start_camera()
            return
        self.running = True
        self._request_recognition_reset()
        self._grabber.resume()
        self.camera_state.configure(text="● Cámara activa", text_color=GREEN)
        self.toggle_btn.configure(text="Pausar cámara")
        self._video_message("")
        self.fps = 0.0
        self.frame_index = 0
        self.fps_start = time.monotonic()
        self._last_fps_refresh = self.fps_start
        self._last_live_refresh = 0.0
        self._frame_loop()

    def _frame_loop(self) -> None:
        """Solo recoge resultados del worker y dibuja: nunca bloquea en MediaPipe."""
        self._loop_job = None
        if self.closed or not self.running:
            return
        processor = self._processor
        if processor is None:
            self._loop_job = self.after(100, self._frame_loop)
            return

        result = processor.poll()
        if result is not None:
            if result[0] == "error":
                self._camera_error(result[1])
                return
            try:
                self._handle_frame(*result[1:])
            except Exception as exc:
                self._camera_error(exc)
                return
        self._loop_job = self.after(self._RESULT_POLL_MS, self._frame_loop)

    def _handle_frame(self, mirror, detect_result, label, score, state, commit, now) -> None:
        if commit is not None:
            self._on_commit(commit.label, now)
        self._refresh_live(label, score, state, now)
        self._render_video(mirror, detect_result, label, score, state, now)
        self._tick_fps(now)

    def _camera_error(self, exc: Exception) -> None:
        self.running = False
        self._release_devices()
        self.camera_state.configure(text="● Reconocimiento detenido", text_color=RED)
        self.toggle_btn.configure(text="Reintentar cámara")
        self._video_message("No se pudo leer la cámara", RED)
        messagebox.showerror("VozEnManos AI", f"Ocurrió un error:\n{exc}")

    def _tick_fps(self, now: float) -> None:
        self.frame_index += 1
        if now - self._last_fps_refresh < self._FPS_REFRESH_INTERVAL:
            return
        elapsed = max(0.001, now - self.fps_start)
        self.fps = self.frame_index / elapsed
        self.frame_index = 0
        self.fps_start = now
        self._last_fps_refresh = now
        color = GREEN if self.fps >= 24 else AMBER if self.fps >= 15 else RED
        self.fps_label.configure(text=f"FPS {self.fps:.0f}", text_color=color)

    # --------------------------------------------------------------- render
    def _layout_video_stage(self) -> None:
        """Centra el vídeo con la proporción real de la cámara."""
        try:
            width = self.video_holder.winfo_width()
            height = self.video_holder.winfo_height()
        except tk.TclError:
            return
        if width < 80 or height < 60:
            return
        aspect = self._video_aspect
        if not 0.4 < aspect < 3.5:
            aspect = 16 / 9
        stage_w = min(width, height * aspect) - 4
        stage_h = stage_w / aspect
        target = (max(80, int(stage_w)), max(45, int(stage_h)))
        try:
            current = (self.video_stage.winfo_width(), self.video_stage.winfo_height())
        except tk.TclError:
            current = (0, 0)
        if current == target:
            return
        self.video_stage.place_configure(
            relx=0.5, rely=0.5, anchor="center",
            relwidth=0, relheight=0,
            width=target[0], height=target[1],
        )

    def _video_resized(self, event) -> None:
        width = max(320, int(event.width) - 4)
        height = max(180, int(event.height) - 4)
        self._video_box = (width, height)
        self._center_video_items()

    def _center_video_items(self) -> None:
        width, height = self._video_box
        if self._video_item is not None:
            self.video_canvas.coords(self._video_item, width // 2, height // 2)
        if self._video_message_item is not None:
            self.video_canvas.coords(self._video_message_item, width // 2, height // 2)

    def _video_message(self, text: str, color: str = MUTED) -> None:
        if self._video_message_item is None:
            return
        if text:
            self.video_canvas.itemconfigure(
                self._video_message_item, text=text, fill=color, state="normal"
            )
            self.video_canvas.tag_raise(self._video_message_item)
        else:
            self.video_canvas.itemconfigure(self._video_message_item, state="hidden")

    def _fit_video_size(self, source_w: int, source_h: int) -> tuple[int, int]:
        box_w, box_h = self._video_box
        if box_w < 80 or box_h < 60 or source_w <= 0 or source_h <= 0:
            return (0, 0)
        max_w = min(box_w, 1600)
        max_h = min(box_h, 900)
        scale = min(max_w / source_w, max_h / source_h)
        return max(1, int(source_w * scale)), max(1, int(source_h * scale))

    def _render_video(self, frame, result, label, score, state, now: float) -> None:
        height, width = frame.shape[:2]
        aspect = width / height if height else self._video_aspect
        if abs(aspect - self._video_aspect) > 0.01:
            self._video_aspect = aspect
            self.after_idle(self._layout_video_stage)
        display_w, display_h = self._fit_video_size(width, height)
        if display_w < 2 or display_h < 2:
            return
        interpolation = cv2.INTER_AREA if display_w < width else cv2.INTER_LINEAR
        display = cv2.resize(frame, (display_w, display_h), interpolation=interpolation)
        if getattr(result, "hand_landmarks", None):
            draw(display, result)

        scale = max(0.72, min(1.32, display_w / 960.0))
        show_hud = bool(self.show_guide.get())
        if show_hud:
            self._paint_hud_background(display, scale)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        if show_hud:
            self._paint_hud_text(pil, label, score, state, now, scale)

        photo = ImageTk.PhotoImage(pil)
        self._image_handle = photo
        if self._video_item is None:
            self._video_item = self.video_canvas.create_image(
                self._video_box[0] // 2, self._video_box[1] // 2, image=photo
            )
        else:
            self.video_canvas.itemconfigure(self._video_item, image=photo)
        # El centro se ajusta en _video_resized; hacerlo aquí añadía dos
        # llamadas Tcl por fotograma sin cambiar nunca la posición.
        if self._video_message_item is not None:
            self.video_canvas.itemconfigure(self._video_message_item, state="hidden")

    def _paint_hud_background(self, frame: np.ndarray, scale: float) -> None:
        """Degradado oscuro en los bordes para que el texto sea legible."""
        height, width = frame.shape[:2]
        top_h = max(44, min(int(68 * scale), height // 3))
        bottom_h = max(42, min(int(72 * scale), height // 3))
        self._apply_vertical_gradient(frame, top_h, from_top=True)
        self._apply_vertical_gradient(frame, bottom_h, from_top=False)
        # Un hilo de color muy sutil separa el HUD del vídeo.
        if width > 30:
            line_y = top_h - 1
            if line_y > 0:
                frame[line_y, 14:width - 14] = (95, 58, 28)

    @staticmethod
    def _apply_vertical_gradient(frame: np.ndarray, size: int,
                                 from_top: bool) -> None:
        height = frame.shape[0]
        if size <= 0:
            return
        ramp = _gradient_alpha(size, from_top)
        region = frame[:size] if from_top else frame[height - size:]
        blended = region.astype(np.float32) * (1.0 - ramp) + _DARK_RGB * ramp
        region[:] = blended.astype(np.uint8)

    def _paint_hud_text(self, image: Image.Image, label: str | None, score: float,
                        state, now: float, scale: float) -> None:
        """HUD minimalista y legible con tipografía real."""
        width, height = image.size
        draw = ImageDraw.Draw(image)
        margin = max(12, int(16 * scale))
        top_h = max(44, min(int(68 * scale), height // 3))
        bottom_h = max(42, min(int(72 * scale), height // 3))
        is_practice = self.mode == "practice"
        is_stable = bool(getattr(state, "stable", False))
        has_hand = label is not None

        caption_font = _font(max(9, int(9.5 * scale)), "semibold")
        detail_size = max(13, int(18 * scale))
        detail_font = _font(detail_size, "bold")
        big_font = _font(max(26, int(40 * scale)), "bold")
        small_font = _font(max(9, int(9.5 * scale)))

        if is_practice:
            target = normalize_label(self.practice_game.target)
            caption = "PRÁCTICA"
            detail = f"Puntos {self.practice_game.score}  ·  Racha {self.practice_game.streak}"
            big_text = target or "—"
            big_color = AMBER_RGB if target in DYNAMIC_LETTERS else GREEN_RGB
            right_caption = "OBJETIVO"
        else:
            game = self.name_game
            if game.complete:
                caption = "¡RETO COMPLETO!"
            elif game.target:
                caption = f"RETO · {game.target}"
            else:
                caption = "MODO LIBRE"
            detail = game.text or "Deletrea tu nombre con las manos"
            expected = game.expected if game.target and not game.complete else None
            if expected:
                big_text = expected
                right_caption = "SIGUIENTE"
                big_color = AMBER_RGB
            else:
                big_text = pretty_label(label) if label else "—"
                right_caption = "AHORA"
                big_color = GREEN_RGB if is_stable else CYAN_RGB if label else MUTED_RGB

        draw.text((margin, int(12 * scale)), caption, font=caption_font,
                  fill=MUTED_RGB, anchor="la")
        max_detail = int(max(120, width * 0.55))
        detail_text = _fit_text(detail, detail_size, "bold", max_detail)
        detail_color = WHITE_RGB if detail and detail != "—" else MUTED_RGB
        draw.text((margin, int(27 * scale)), detail_text, font=detail_font,
                  fill=detail_color, anchor="la")

        right = width - margin
        draw.text((right, int(10 * scale)), right_caption, font=caption_font,
                  fill=MUTED_RGB, anchor="ra")
        draw.text((right, int(22 * scale)), big_text, font=big_font,
                  fill=big_color, anchor="ra")

        # Barra de progreso de retención y estado inferior.
        status_color = GREEN_RGB if is_stable else AMBER_RGB if has_hand else MUTED_RGB
        if self.predictor is None:
            status = "Modelo no disponible"
            confidence = ""
        elif not has_hand:
            status = "Acerca una mano a la cámara"
            confidence = "Sin mano"
        elif is_stable:
            status = "Letra confirmada"
            confidence = f"{score:.0%}"
        elif getattr(state, "candidate", None):
            status = "Mantén la seña…"
            confidence = f"{score:.0%} · umbral {self.args.umbral:.0%}"
        else:
            status = "Haz una letra del abecedario"
            confidence = f"{score:.0%} · umbral {self.args.umbral:.0%}"
        status_y = height - bottom_h + max(5, int(7 * scale))
        draw.ellipse(
            (margin, status_y + int(3 * scale),
             margin + max(4, int(5 * scale)), status_y + int(8 * scale)),
            fill=status_color,
        )
        draw.text((margin + int(10 * scale), status_y), status,
                  font=small_font, fill=WHITE_RGB, anchor="la")
        if confidence:
            draw.text((width - margin, status_y), confidence,
                      font=small_font, fill=MUTED_RGB, anchor="ra")

        bar_y = status_y + int(15 * scale)
        bar_h = max(3, int(4 * scale))
        bar_left, bar_right = margin, width - margin
        draw.rounded_rectangle(
            (bar_left, bar_y, bar_right, bar_y + bar_h),
            radius=bar_h // 2, fill=(24, 39, 56),
        )
        progress = 0.0
        try:
            progress = min(1.0, max(0.0, state.elapsed / self.args.estabilidad))
        except (AttributeError, ZeroDivisionError):
            progress = 0.0
        if progress > 0 and bar_right > bar_left:
            draw.rounded_rectangle(
                (bar_left, bar_y, bar_left + (bar_right - bar_left) * progress,
                 bar_y + bar_h),
                radius=bar_h // 2,
                fill=GREEN_RGB if is_stable else CYAN_RGB,
            )

        if width >= 620:
            self._paint_alphabet(image, draw, scale, label, is_practice, margin)

        if self.hud_feedback and now < self.hud_feedback_until:
            feedback_size = max(12, int(16 * scale))
            feedback_font = _font(feedback_size, "bold")
            feedback = _fit_text(self.hud_feedback, feedback_size, "bold", width - 40)
            fx = width // 2
            fy = top_h + int(12 * scale)
            draw.text((fx + 1, fy + 1), feedback, font=feedback_font,
                      fill=(0, 0, 0), anchor="ma")
            draw.text((fx, fy), feedback, font=feedback_font,
                      fill=_rgb(self.hud_feedback_color), anchor="ma")

    def _paint_alphabet(self, image: Image.Image, draw: ImageDraw.ImageDraw,
                        scale: float, label: str | None, is_practice: bool,
                        margin: int) -> None:
        width, height = image.size
        letters = ALL_LETTERS
        count = len(letters)
        gap = max(2, int(2 * scale))
        available_key = tuple(normalize_label(value) for value in self.available_letters)
        available = set(available_key)
        current = normalize_label(label) if label else None
        target = normalize_label(self.practice_game.target) if is_practice else None
        if not is_practice and self.name_game.target and not self.name_game.complete:
            target = self.name_game.expected
        usable = width - margin * 2
        box_w = (usable - gap * (count - 1)) / count
        if box_w < 16:
            return
        box_h = max(20, int(24 * scale))
        top = height - box_h - max(4, int(5 * scale))
        font_size = max(8, min(12, int(box_w * 0.54)))
        letter_font = _font(font_size, "bold")
        small_font = _font(max(7, font_size - 1), "bold")
        text_y = top + box_h / 2 - max(0, int(0.5 * scale))
        radius = max(3, int(4 * scale))

        # La tira es estática salvo el resaltado: se dibuja una vez por tamaño
        # y se pega como capa. Antes se redibujaban 27 cajas y 27 textos por frame.
        key = (width, height, box_w, box_h, gap, top, margin, font_size, scale, available_key)
        cached = self._alphabet_cache
        if cached is None or cached[0] != key:
            # Capa del alto de la tira, no del frame completo: pegarla cuesta
            # unas décimas de milisegundo en lugar de un par de milisegundos.
            overlay = Image.new("RGBA", (width, box_h), (0, 0, 0, 0))
            layer = ImageDraw.Draw(overlay)
            local_y = text_y - top
            for index, letter in enumerate(letters):
                left = margin + index * (box_w + gap)
                right = left + box_w
                if letter in available:
                    layer.rounded_rectangle(
                        (left, 0, right, box_h), radius=radius,
                        fill=(20, 35, 52, 255),
                    )
                    text_color = (216, 233, 250, 255)
                else:
                    text_color = (*DIM_RGB, 255)
                chosen_font = letter_font if len(letter) == 1 else small_font
                layer.text(
                    ((left + right) / 2, local_y), letter,
                    font=chosen_font, fill=text_color, anchor="mm",
                )
            self._alphabet_cache = (key, overlay)
            cached = self._alphabet_cache
        image.paste(cached[1], (0, top), cached[1])

        for value, fill, text_color, outline in (
            (current, CYAN_RGB, (7, 18, 29), None),
            (target if target != current else None, None, AMBER_RGB, AMBER_RGB),
        ):
            if value not in letters:
                continue
            index = letters.index(value)
            left = margin + index * (box_w + gap)
            right = left + box_w
            box = (left, top, right, top + box_h)
            if fill is not None:
                draw.rounded_rectangle(box, radius=radius, fill=fill)
            if outline is not None:
                draw.rounded_rectangle(
                    box, radius=radius, outline=outline,
                    width=max(1, int(1.5 * scale)),
                )
            chosen_font = letter_font if len(value) == 1 else small_font
            draw.text(
                ((left + right) / 2, text_y), value,
                font=chosen_font, fill=text_color, anchor="mm",
            )

    def _refresh_live(self, label: str | None, score: float, state, now: float) -> None:
        self.current_label = label
        self.current_score = score
        self.current_state = state
        if now - self._last_live_refresh < self._LIVE_REFRESH_INTERVAL:
            return
        self._last_live_refresh = now

        if self.predictor is None:
            self.letter_label.configure(text="—", text_color=DIM)
            self.live_status.configure(text="○ Modelo no disponible", text_color=AMBER)
            self._set_progress(self.score_bar, 0.0, "_last_score_value")
            self.score_label.configure(text="Confianza: --")
            self._set_progress(self.hold_bar, 0.0, "_last_hold_value")
            self.hold_label.configure(text=f"Retención: 0.00 / {self.args.estabilidad:.2f} s")
            return

        stable = bool(state.stable)
        if label:
            color = GREEN if stable else CYAN
        else:
            color = DIM
        self.letter_label.configure(
            text=pretty_label(label) if label else "—", text_color=color,
        )
        self._set_progress(self.score_bar, max(0.0, min(1.0, score)), "_last_score_value")
        self.score_label.configure(
            text=f"Confianza: {score:.2f}  ·  Umbral: {self.args.umbral:.2f}"
        )
        progress = min(1.0, max(0.0, state.elapsed / self.args.estabilidad))
        self._set_progress(self.hold_bar, progress, "_last_hold_value")
        self.hold_label.configure(
            text=f"Retención: {state.elapsed:.2f} / {self.args.estabilidad:.2f} s"
        )
        if label is None:
            self.live_status.configure(text="○ Acerca una mano a la cámara", text_color=AMBER)
        elif stable:
            self.live_status.configure(text="● Letra confirmada", text_color=GREEN)
        elif state.candidate:
            self.live_status.configure(text="◌ Mantén la seña…", text_color=AMBER)
        else:
            self.live_status.configure(text="○ Haz una letra del abecedario", text_color=MUTED)

    def _set_progress(self, bar: ctk.CTkProgressBar, value: float, attribute: str) -> None:
        previous = getattr(self, attribute)
        if abs(previous - value) < 0.006:
            return
        setattr(self, attribute, value)
        bar.set(value)

    # --------------------------------------------------------------- juego
    def _on_commit(self, letter: str, now: float) -> None:
        if self.mode == "practice":
            event = self.practice_game.accept(letter)
            if event.kind == "correct":
                self.hud_feedback = f"¡Correcto! +{event.score} puntos"
                self.hud_feedback_color = GREEN
                self.hud_feedback_until = now + 1.1
                self.last_practice_feedback = f"¡Correcto! {event.letter} suma {event.score} puntos."
                if self.autovoice.get():
                    self.voice.say("Correcto")
                if self.practice_game.streak and self.practice_game.streak % 5 == 0:
                    try:
                        Celebration(
                            self, f"¡RACHA DE {self.practice_game.streak}!",
                            f"{self.practice_game.score} puntos",
                        )
                    except Exception:
                        pass
            elif event.kind == "wrong":
                self.hud_feedback = f"Era {event.target}"
                self.hud_feedback_color = RED
                self.hud_feedback_until = now + 1.2
                self.last_practice_feedback = f"Era {event.target}. Inténtalo de nuevo."
                if self.autovoice.get():
                    self.voice.say(f"Era {letter_name(event.target)}")
            self._refresh_practice_ui()
            return

        event = self.name_game.accept(letter)
        if event.kind in ("added", "correct"):
            self.hud_feedback = f"Letra {letter}"
            self.hud_feedback_color = GREEN
            self.hud_feedback_until = now + 0.9
            if self.autovoice.get():
                self.voice.say(letter_name(letter))
            self._toast(f"Añadida {letter}.")
        elif event.kind == "wrong":
            self.hud_feedback = f"Esperaba {event.expected}"
            self.hud_feedback_color = RED
            self.hud_feedback_until = now + 1.2
            self._toast(f"Esperaba {event.expected}; llegó {event.letter}.")
            if self.autovoice.get():
                self.voice.say(f"Esperaba {letter_name(event.expected)}")
        elif event.kind == "complete":
            self.hud_feedback = f"¡Muy bien, {self.name_game.text}!"
            self.hud_feedback_color = GREEN
            self.hud_feedback_until = now + 3.0
            self._celebrate_name()
        self._refresh_name_ui()

    def _refresh_name_ui(self) -> None:
        text = self.name_game.text
        self.spelled_label.configure(
            text=text or "—", text_color=WHITE if text else DIM,
        )
        if self.name_game.target:
            self.target_progress.set(self.name_game.progress)
            expected = self.name_game.expected or "¡completo!"
            self.expected_label.configure(
                text=f"Siguiente: {expected}  ·  {self.name_game.index}/{len(self.name_game.target)}"
            )
            self.target_info.configure(
                text=f"Reto activo: {self.name_game.target}. "
                     f"Aciertos: {self.name_game.hits} · Errores: {self.name_game.mistakes}"
            )
        else:
            self.target_progress.set(1 if text else 0)
            self.expected_label.configure(text="Modo libre: deletrea y pulsa ¡Listo!")
            self.target_info.configure(
                text="Escribe tu nombre o elige un reto. La app te dirá qué letra sigue."
            )
        state = "normal" if text else "disabled"
        self.undo_btn.configure(state=state)
        self.clear_btn.configure(state=state)
        self.copy_btn.configure(state=state)
        self.speak_btn.configure(state="normal")

    def _refresh_practice_ui(self) -> None:
        target = self.practice_game.target
        if target:
            self.practice_letter_label.configure(
                text=target,
                text_color=AMBER if target in DYNAMIC_LETTERS else GREEN,
            )
            self.practice_name_label.configure(
                text=f"{letter_name(target)}" + ("  ·  CON MOVIMIENTO" if target in DYNAMIC_LETTERS else "")
            )
            self.practice_hint_label.configure(text=letter_hint(target))
            self.practice_tip_label.configure(text=letter_tip(target))
        else:
            self.practice_letter_label.configure(text="—", text_color=DIM)
            self.practice_name_label.configure(text="Sin letras entrenadas")
            self.practice_hint_label.configure(
                text="Recolecta letras y entrena un modelo para practicar."
            )
            self.practice_tip_label.configure(text="")
        self.practice_score_label.configure(text=f"Puntos: {self.practice_game.score}")
        self.practice_streak_label.configure(text=f"Racha: {self.practice_game.streak}")
        self.practice_stats_label.configure(
            text=(
                f"Aciertos: {self.practice_game.hits} · Errores: {self.practice_game.mistakes} · "
                f"Mejor racha: {self.practice_game.best_streak}"
            )
        )
        self.practice_feedback_label.configure(
            text=self.last_practice_feedback or "Haz la letra frente a la cámara."
        )

    def practice_next(self) -> None:
        if not self.practice_game.available:
            self._toast("No hay letras entrenadas para practicar.")
            return
        self.practice_game.next_letter()
        self.last_practice_feedback = "Nueva letra. ¡Tú puedes!"
        self._refresh_practice_ui()

    def practice_letter(self, letter: str) -> None:
        if letter not in self.available_letters:
            self._toast(f"La letra {letter} aún no está entrenada. Recolecta muestras y entrena.")
            return
        self.mode = "practice"
        self.practice_game.set_target(letter)
        self.last_practice_feedback = f"Practica la letra {letter}."
        self.tabs.set("Practicar")
        self._refresh_practice_ui()

    def _start_target(self) -> None:
        target = normalize_name(self.target_var.get())
        if not target:
            self._toast("Escribe un nombre para comenzar el reto.")
            return
        missing = [letter for letter in target if letter not in self.available_letters]
        if missing:
            messagebox.showwarning(
                "Letras pendientes",
                "El modelo aún no reconoce: " + ", ".join(sorted(set(missing)))
                + ".\n\nRecolecta esas letras y vuelve a entrenar, o prueba otro nombre.",
            )
            return
        self.mode = "write"
        self.name_game = NameGame(target, available=set(self.available_letters))
        self.celebrated = False
        self._request_recognition_reset()
        self.tabs.set("Escribir")
        self._refresh_name_ui()
        self._toast(f"Reto iniciado: {target}")

    def _start_free(self) -> None:
        self.mode = "write"
        self.name_game = NameGame(available=set(self.available_letters))
        self.target_var.set("")
        self.celebrated = False
        self._request_recognition_reset()
        self.tabs.set("Escribir")
        self._refresh_name_ui()
        self._toast("Modo libre activo. Deletrea tu nombre.")

    def _celebrate_name(self) -> None:
        if self.celebrated:
            return
        text = self.name_game.text or self.name_game.target
        if not text:
            self._toast("Todavía no hay letras para celebrar.")
            return
        self.celebrated = True
        try:
            Celebration(self, "¡NOMBRE COMPLETO!", text)
        except Exception:
            pass
        if self.autovoice.get():
            self.voice.say(f"Muy bien, {text}")
        try:
            path = self._save_transcript(text)
            self._toast(f"¡Muy bien, {text}! Guardado en {path.name}.")
        except Exception:
            self._toast(f"¡Muy bien, {text}!")

    def _save_transcript(self, text: str) -> Path:
        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = TRANSCRIPTS_DIR / f"nombre_{stamp}.txt"
        path.write_text(
            f"Fecha: {datetime.now().isoformat(timespec='seconds')}\n"
            f"Objetivo: {self.name_game.target or '(modo libre)'}\n"
            f"Nombre: {text}\n",
            encoding="utf-8",
        )
        return path

    # ------------------------------------------------------------- acciones
    def _toast(self, message: str) -> None:
        if self.closed:
            return
        if self.toast_job is not None:
            self.after_cancel(self.toast_job)
        self.bottom_status.configure(text=message)
        self.toast_job = self.after(2200, self._restore_status)

    def _restore_status(self) -> None:
        self.toast_job = None
        if not self.closed:
            self.bottom_status.configure(text=self.model_status_text)

    def clear_text(self) -> None:
        self.name_game.clear()
        self.celebrated = False
        self._refresh_name_ui()
        self._toast("Texto limpiado. Suelta la mano para repetir una letra.")

    def undo_text(self) -> None:
        removed = self.name_game.undo()
        self.celebrated = False
        self._refresh_name_ui()
        if removed:
            self._toast(f"Se borró la letra {removed}.")
        else:
            self._toast("No hay letras para borrar.")

    def copy_text(self) -> None:
        text = self.name_game.text.strip()
        if not text:
            self._toast("No hay texto para copiar.")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._toast("Nombre copiado al portapapeles.")

    def speak_text(self) -> None:
        text = self.name_game.text
        if text:
            self.voice.say(text)
            self._toast(f"Pronunciando: {text}")
        elif self.name_game.target:
            self.voice.say(self.name_game.target)
            self._toast(f"Pronunciando: {self.name_game.target}")
        else:
            self._toast("No hay texto para pronunciar.")

    def finish_free(self) -> None:
        if self.name_game.text:
            self._celebrate_name()
        elif self.name_game.target and self.name_game.complete:
            self._celebrate_name()
        else:
            self._toast("Deletrea al menos una letra antes de celebrar.")

    def toggle_camera(self) -> None:
        if self.closed:
            return
        if self._grabber is None:
            self.start_camera()
            return
        if self.running:
            self.running = False
            self._grabber.pause()
            if self._loop_job is not None:
                try:
                    self.after_cancel(self._loop_job)
                except Exception:
                    pass
                self._loop_job = None
            self.camera_state.configure(text="● Cámara en pausa", text_color=AMBER)
            self.toggle_btn.configure(text="Reanudar cámara")
            self.fps_label.configure(text="FPS --", text_color=MUTED)
            self._video_message("CÁMARA EN PAUSA")
        else:
            self._resume_camera()

    def _release_devices(self) -> None:
        # El worker se detiene antes de cerrar el detector que está usando.
        processor = self._processor
        self._processor = None
        if processor is not None:
            processor.stop()
        grabber = self._grabber
        self._grabber = None
        if grabber is not None:
            grabber.stop()
        elif self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        if self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None

    def on_close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.running = False
        if self.toast_job is not None:
            self.after_cancel(self.toast_job)
            self.toast_job = None
        if self._loop_job is not None:
            try:
                self.after_cancel(self._loop_job)
            except Exception:
                pass
            self._loop_job = None
        self._release_devices()
        self.voice.close()
        self.destroy()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interfaz gráfica del abecedario LSM.")
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--umbral", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--estabilidad", type=float, default=DEFAULT_DURATION)
    parser.add_argument("--gracia", type=float, default=DEFAULT_GRACE)
    parser.add_argument("--modelo", default=None, help="Modelo .joblib a utilizar")
    parser.add_argument("--practicar", action="store_true", help="Abrir directamente la pestaña de práctica")
    args = parser.parse_args(argv)
    if not 0 < args.umbral <= 1 or args.estabilidad <= 0 or args.gracia < 0:
        parser.error("Revisa parámetros: 0 < umbral <= 1; estabilidad > 0; gracia >= 0")

    if args.modelo is None:
        model_path, used_demo = default_model_path()
        if used_demo:
            print(
                "El modelo principal todavía no contiene letras del abecedario. "
                f"Se usará la demo: {model_path.name}"
            )
        args.modelo = str(model_path)

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    # El tamaño de ventana se controla en píxeles reales para que nunca exceda
    # la pantalla; los widgets conservan su escalado de DPI automático.
    ctk.set_window_scaling(1.0)
    try:
        app = VozEnManosApp(args)
        app.mainloop()
    except Exception as exc:
        print(f"No se pudo iniciar la interfaz: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
