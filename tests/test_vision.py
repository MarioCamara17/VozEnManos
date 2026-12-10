"""Pruebas del HUD: colores BGR y dibujo sin errores de OpenCV."""
from __future__ import annotations

import numpy as np

from vozenmanos.vision import banner, big_letter, hud_color, progress_bar


def test_hud_color_hex_to_bgr() -> None:
    # #31DCA7 -> R=49, G=220, B=167 -> BGR=(167, 220, 49)
    assert hud_color("#31DCA7") == (167, 220, 49)
    assert hud_color("31DCA7") == (167, 220, 49)


def test_hud_color_keeps_bgr_sequences() -> None:
    assert hud_color((60, 235, 160)) == (60, 235, 160)
    assert hud_color((60, 235, 160, 255)) == (60, 235, 160)
    assert hud_color([10, 20, 30]) == (10, 20, 30)


def test_hud_color_fallback() -> None:
    assert hud_color(None) == (255, 255, 255)
    assert hud_color("no-es-color") == (255, 255, 255)
    assert hud_color((1, 2)) == (255, 255, 255)


def test_hud_helpers_accept_hex_colors() -> None:
    frame = np.zeros((240, 640, 3), dtype=np.uint8)
    banner(frame, ["HUD OK"], color="#31DCA7")
    big_letter(frame, "A", color="#25D3E3")
    progress_bar(frame, 0.5, color="#F4B45C")
    assert frame.shape == (240, 640, 3)
