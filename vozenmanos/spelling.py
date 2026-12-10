"""Lógica de deletreo, retos de nombre y práctica de letras.

La misma lógica se usa en la interfaz de escritorio y en la ventana OpenCV.
Así el comportamiento de "mantén la letra para confirmarla" es idéntico en
todos los modos.
"""
from __future__ import annotations

import random
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from .letters import (
    ALL_LETTERS,
    NAME_LETTERS,
    NEUTRAL_LABEL,
    is_letter,
    normalize_label,
)
from .recognition import PredictionState, StabilityFilter


def normalize_name(value: str | None) -> str:
    """Prepara un nombre para el reto: mayúsculas, sin acentos ni espacios.

    La Ñ se convierte en N porque el abecedario simplificado solo usa A–Z. Los
    acentos se convierten a su letra base (Á → A) y se descartan signos y
    espacios. El resultado solo contiene letras A-Z.
    """
    text = str(value or "").strip().upper().replace("Ñ", "N")
    text = unicodedata.normalize("NFD", text)
    text = "".join(character for character in text if not unicodedata.combining(character))
    return "".join(character for character in text if character in NAME_LETTERS)


@dataclass(frozen=True)
class NameEvent:
    kind: str
    letter: str
    expected: str | None = None
    message: str = ""


@dataclass
class NameGame:
    """Reto de escritura de un nombre o modo libre.

    En modo libre cada letra confirmada se añade al texto. Con un objetivo, solo
    avanza cuando la letra coincide con la siguiente del nombre.
    """

    target: str = ""
    available: set[str] | None = None
    typed: list[str] = field(default_factory=list)
    index: int = 0
    hits: int = 0
    mistakes: int = 0
    streak: int = 0
    best_streak: int = 0
    complete: bool = False
    last_event: NameEvent | None = None

    def __post_init__(self) -> None:
        if self.available is not None:
            self.available = {normalize_label(value) for value in self.available}
        if self.target:
            self.set_target(self.target)

    @property
    def free(self) -> bool:
        return not self.target

    @property
    def text(self) -> str:
        return "".join(self.typed)

    @property
    def expected(self) -> str | None:
        if self.free or self.complete or self.index >= len(self.target):
            return None
        return self.target[self.index]

    @property
    def progress(self) -> float:
        if self.free:
            return 1.0 if self.typed else 0.0
        return min(1.0, self.index / len(self.target)) if self.target else 0.0

    @property
    def missing_letters(self) -> list[str]:
        if self.available is None or self.free:
            return []
        return sorted({letter for letter in self.target if letter not in self.available})

    def set_target(self, target: str | None) -> None:
        self.target = normalize_name(target)
        self.typed.clear()
        self.index = 0
        self.hits = 0
        self.mistakes = 0
        self.streak = 0
        self.best_streak = 0
        self.complete = False
        self.last_event = None

    def clear(self, keep_target: bool = True) -> None:
        self.typed.clear()
        self.index = 0
        self.complete = False
        self.streak = 0
        self.last_event = None
        if not keep_target:
            self.target = ""

    def reset_stats(self) -> None:
        self.hits = 0
        self.mistakes = 0
        self.streak = 0
        self.best_streak = 0

    def accept(self, label: str | None) -> NameEvent:
        """Procesa una letra confirmada y devuelve el resultado."""
        letter = normalize_label(label)
        if not is_letter(letter):
            return NameEvent("ignored", letter, self.expected)

        if self.free:
            self.typed.append(letter)
            self.hits += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            event = NameEvent("added", letter, None, f"Añadida {letter}")
            self.last_event = event
            return event

        if self.complete:
            return NameEvent("ignored", letter, None, "El nombre ya está completo")

        event = NameEvent("ignored", letter, self.expected)
        for character in letter:
            if character not in NAME_LETTERS:
                continue
            expected = self.expected
            if expected is None:
                break
            if character != expected:
                self.mistakes += 1
                self.streak = 0
                event = NameEvent(
                    "wrong",
                    character,
                    expected,
                    f"Esperaba {expected}, llegó {character}",
                )
                break
            self.typed.append(character)
            self.index += 1
            self.hits += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            if self.index >= len(self.target):
                self.complete = True
                event = NameEvent("complete", character, None, f"¡Nombre completo: {self.text}!")
            else:
                event = NameEvent("correct", character, self.expected, f"Correcto: {character}")
        self.last_event = event
        return event

    def undo(self) -> str | None:
        if not self.typed:
            return None
        removed = self.typed.pop()
        if not self.free:
            self.index = min(self.index, len(self.typed))
        self.complete = False
        self.streak = 0
        return removed


@dataclass(frozen=True)
class PracticeEvent:
    kind: str
    letter: str
    target: str | None = None
    score: int = 0


@dataclass
class PracticeGame:
    """Juego de práctica: muestra una letra objetivo y lleva racha/puntaje."""

    letters: list[str] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)
    target: str | None = None
    score: int = 0
    hits: int = 0
    mistakes: int = 0
    streak: int = 0
    best_streak: int = 0
    last_event: PracticeEvent | None = None

    def __post_init__(self) -> None:
        self.letters = [letter for letter in self.letters if is_letter(letter)]
        if not self.letters:
            self.target = None
            return
        self.next_letter()

    @property
    def available(self) -> bool:
        return bool(self.letters)

    def next_letter(self) -> str | None:
        if not self.letters:
            self.target = None
            return None
        choices = [letter for letter in self.letters if letter != self.target] or self.letters
        self.target = self.rng.choice(choices)
        return self.target

    def set_target(self, letter: str | None) -> None:
        label = normalize_label(letter)
        if label in self.letters:
            self.target = label

    def accept(self, label: str | None) -> PracticeEvent:
        letter = normalize_label(label)
        if self.target is None:
            event = PracticeEvent("ignored", letter)
            self.last_event = event
            return event
        if letter == self.target:
            self.hits += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            gained = 10 + (self.streak - 1) * 2
            self.score += gained
            previous = self.target
            self.next_letter()
            event = PracticeEvent("correct", letter, previous, gained)
        else:
            self.mistakes += 1
            self.streak = 0
            event = PracticeEvent("wrong", letter, self.target, 0)
        self.last_event = event
        return event


@dataclass(frozen=True)
class Commit:
    """Una letra que el filtro de estabilidad acaba de confirmar."""

    label: str
    score: float
    state: PredictionState


class LetterTyper:
    """Convierte predicciones estables en letras confirmadas, sin repetirlas.

    Para escribir una letra repetida (por ejemplo la A de "ANA") hay que soltar
    la mano o pasar por NEUTRO antes de volver a hacer la seña.
    """

    def __init__(self, stability: StabilityFilter, grace: float = 0.30):
        self.stability = stability
        self.grace = float(grace)
        self.last_committed: str | None = None
        self.no_hand_since: float | None = None

    def reset(self) -> None:
        self.stability.reset()
        self.last_committed = None
        self.no_hand_since = None

    def update(
        self,
        label: str | None,
        score: float,
        has_hand: bool,
        now: float,
    ) -> tuple[Commit | None, PredictionState]:
        state = self.stability.update(label, score, has_hand, now)

        if not has_hand:
            if self.no_hand_since is None:
                self.no_hand_since = now
            elif now - self.no_hand_since >= self.grace:
                self.last_committed = None
        else:
            self.no_hand_since = None

        candidate = state.candidate
        if not state.stable or not candidate:
            return None, state

        if candidate == NEUTRAL_LABEL:
            self.last_committed = None
            return None, state

        if not is_letter(candidate):
            # Un modelo antiguo o una etiqueta desconocida no debe escribirse.
            self.last_committed = candidate
            return None, state

        if candidate == self.last_committed:
            return None, state

        self.last_committed = candidate
        return Commit(candidate, float(score), state), state


def available_letters_for(classes: Iterable[str]) -> list[str]:
    """Letras presentes en un modelo, en orden del abecedario."""
    order = {label: index for index, label in enumerate(ALL_LETTERS)}
    values = {normalize_label(value) for value in classes if is_letter(value)}
    return sorted(values, key=lambda value: order.get(value, len(order)))
