"""Regresiones del pipeline fluido: worker de inferencia y cachés del HUD."""
from __future__ import annotations

import types

import numpy as np

from vozenmanos.app import InferenceWorker, _fit_text, _gradient_alpha
from vozenmanos.recognition import StabilityFilter
from vozenmanos.spelling import LetterTyper


def _fake_app() -> types.SimpleNamespace:
    result = types.SimpleNamespace(hand_landmarks=[])
    detector = types.SimpleNamespace(detect_for_video=lambda image, ts: result)
    return types.SimpleNamespace(
        _DETECT_WIDTH=64,
        _PREDICT_INTERVAL=0.06,
        detector=detector,
        smoothed=None,
        typer=LetterTyper(StabilityFilter(0.6, 0.5, 0.3)),
    )


def test_worker_process_publishes_frame_with_copied_state() -> None:
    app = _fake_app()
    worker = InferenceWorker(app)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    result = worker._process(frame, 1.0)

    assert result[0] == "frame"
    assert result[1].shape == (64, 64, 3)
    assert result[3] is None  # sin mano no hay etiqueta
    assert result[5] is not app.typer.stability.state
    assert result[6] is None  # sin letra confirmada


def test_worker_detects_every_frame_without_reusing_landmarks() -> None:
    calls = []

    def detect(image, ts):
        calls.append(ts)
        points = [
            types.SimpleNamespace(x=0.2 + 0.01 * (i + len(calls)), y=0.3 + 0.01 * i, z=0.0)
            for i in range(21)
        ]
        return types.SimpleNamespace(hand_landmarks=[points])

    app = _fake_app()
    app.detector = types.SimpleNamespace(detect_for_video=detect)
    worker = InferenceWorker(app)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    first = worker._process(frame, 1.0)
    second = worker._process(frame, 2.0)

    assert len(calls) == 2
    assert first[2] is not second[2]


def test_worker_poll_returns_only_latest_result() -> None:
    worker = InferenceWorker(_fake_app())
    worker._publish(("frame", "viejo"))
    worker._publish(("frame", "nuevo"))

    assert worker.poll() == ("frame", "nuevo")
    assert worker.poll() is None


def test_gradient_alpha_is_cached_and_has_expected_shape() -> None:
    first = _gradient_alpha(48, True)
    assert first is _gradient_alpha(48, True)
    assert first.shape == (48, 1, 1)
    assert first[0, 0, 0] > first[-1, 0, 0]


def test_fit_text_keeps_short_strings() -> None:
    assert _fit_text("ANA", 18, "bold", 300) == "ANA"
    assert "…" in _fit_text("DELETREANDO TU NOMBRE", 18, "bold", 40)
