"""Salida de voz local en un hilo separado.

Nunca se debe llamar a Tk desde este hilo. Si pyttsx3 no está disponible, el
resto de la aplicación debe seguir funcionando sin voz.
"""
from __future__ import annotations

import queue
import threading


class SpeechWorker:
    def __init__(self, rate: int = 155):
        self.rate = int(rate)
        self.queue: queue.Queue[str | None] = queue.Queue(maxsize=8)
        self.error: str | None = None
        self.available = True
        self._closed = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="vozenmanos-tts")
        self.thread.start()

    def say(self, text: str) -> bool:
        """Encola una frase. Devuelve False si no se pudo encolar."""
        message = " ".join(str(text).split())
        if not message or self._closed or not self.available:
            return False
        try:
            self.queue.put_nowait(message)
            return True
        except queue.Full:
            # Es preferible omitir voz antes que bloquear la interfaz.
            return False

    def _run(self) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            # Preferir una voz en español si el sistema tiene una instalada.
            try:
                voices = engine.getProperty("voices") or []
                for voice in voices:
                    description = f"{getattr(voice, 'name', '')} {getattr(voice, 'id', '')}".lower()
                    if any(token in description for token in (
                        "spanish", "español", "espanol", "es_", "es-", "helena", "sabina", "laura",
                    )):
                        engine.setProperty("voice", voice.id)
                        break
            except Exception:
                pass
        except Exception as exc:
            self.error = str(exc)
            self.available = False
            print("TTS no disponible:", exc)
            return

        while True:
            phrase = self.queue.get()
            if phrase is None:
                break
            try:
                engine.say(phrase)
                engine.runAndWait()
            except Exception as exc:
                self.error = str(exc)
                self.available = False
                print("Error al pronunciar:", exc)
                break

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while True:
            try:
                self.queue.put_nowait(None)
                break
            except queue.Full:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break
