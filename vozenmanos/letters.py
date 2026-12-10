"""Metadatos del abecedario de Lengua de Señas Mexicana (LSM).

Este proyecto usa una versión **simplificada** del abecedario: solo las letras
A–Z. Se retiraron la Ñ y las letras dobles LL y RR para reducir el número de
clases y facilitar la recolección, el entrenamiento y la demo.

Las descripciones son una guía de práctica basada en la lámina del alfabeto
LSM. No sustituyen la validación con una persona usuaria competente ni con
material oficial: antes de entrenar, confirma cada seña con una fuente
confiable.

El proyecto reconoce gestos *estáticos*. Algunas letras de la lámina incluyen
movimiento (J, K, X, Z). Se pueden recolectar y el modelo puede aprender la pose
final, pero la precisión será menor y no debe presentarse como traducción
completa de la LSM.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

NEUTRAL_LABEL = "NEUTRO"


@dataclass(frozen=True)
class LetterInfo:
    """Descripción breve de una letra para la interfaz y la práctica."""

    label: str
    name: str
    hint: str
    tip: str
    difficulty: int
    dynamic: bool


# Abecedario simplificado: A–Z, sin Ñ, LL ni RR.
ALPHABET: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

CORE_LETTERS: tuple[str, ...] = ALPHABET
EXTRA_LETTERS: tuple[str, ...] = ()
ALL_LETTERS: tuple[str, ...] = ALPHABET
NAME_LETTERS: frozenset[str] = frozenset(ALPHABET)
VALID_LABELS: frozenset[str] = frozenset(ALL_LETTERS) | {NEUTRAL_LABEL}

# Letras que en la lámina incluyen un movimiento o un giro marcado.
DYNAMIC_LETTERS: tuple[str, ...] = ("J", "K", "X", "Z")
STATIC_LETTERS: tuple[str, ...] = tuple(
    letter for letter in ALL_LETTERS if letter not in DYNAMIC_LETTERS
)

LETTER_INFO: dict[str, LetterInfo] = {
    "A": LetterInfo("A", "a", "Puño cerrado con el pulgar al costado.",
                    "Cierra la mano sin apretar; el pulgar queda al lado, no frente a los dedos.", 1, False),
    "B": LetterInfo("B", "be", "Mano abierta, dedos juntos y palma al frente.",
                    "Sube la mano con la palma hacia la cámara y los dedos pegados.", 1, False),
    "C": LetterInfo("C", "ce", "Mano curvada formando una C.",
                    "Separa un poco los dedos y curva la palma como si sostuvieras un vaso.", 1, False),
    "D": LetterInfo("D", "de", "Índice extendido hacia arriba; el resto en puño.",
                    "Mantén el índice firme y el pulgar recogido.", 1, False),
    "E": LetterInfo("E", "e", "Puño con el pulgar cruzado al frente.",
                    "Aprieta suavemente y cruza el pulgar sobre los dedos.", 2, False),
    "F": LetterInfo("F", "efe", "Mano abierta con el pulgar separado.",
                    "Revisa la lámina: la separación del pulgar distingue esta letra.", 2, False),
    "G": LetterInfo("G", "ge", "Índice extendido horizontalmente.",
                    "Gira la muñeca para apuntar el índice hacia un lado.", 2, False),
    "H": LetterInfo("H", "hache", "Índice y medio extendidos horizontalmente.",
                    "Mantén los dos dedos juntos y horizontales.", 2, False),
    "I": LetterInfo("I", "i", "Meñique extendido; el resto en puño.",
                    "Levanta solo el meñique y mantén la muñeca estable.", 1, False),
    "J": LetterInfo("J", "jota", "Meñique extendido y traza una J en el aire.",
                    "Haz el movimiento de J; la pose final se parece a la I.", 3, True),
    "K": LetterInfo("K", "ka", "Índice y medio arriba, pulgar entre ellos.",
                    "Abre los dedos y coloca el pulgar en el centro.", 3, True),
    "L": LetterInfo("L", "ele", "Índice y pulgar formando una L.",
                    "Separa índice y pulgar en ángulo recto.", 1, False),
    "M": LetterInfo("M", "eme", "Tres dedos sobre el pulgar.",
                    "Dobla índice, medio y anular sobre el pulgar.", 3, False),
    "N": LetterInfo("N", "ene", "Dos dedos sobre el pulgar.",
                    "Dobla índice y medio sobre el pulgar.", 2, False),
    "O": LetterInfo("O", "o", "Dedos curvados formando una O.",
                    "Junta las puntas sin cerrar del todo.", 1, False),
    "P": LetterInfo("P", "pe", "Índice y medio hacia abajo; pulgar recogido.",
                    "Gira la mano y mantén los dedos juntos.", 3, False),
    "Q": LetterInfo("Q", "cu", "Pulgar e índice hacia abajo formando un círculo.",
                    "Revisa la lámina: la mano apunta hacia abajo.", 3, False),
    "R": LetterInfo("R", "erre", "Índice y medio cruzados.",
                    "Cruza el índice sobre el medio sin separar demasiado la mano.", 2, False),
    "S": LetterInfo("S", "ese", "Puño cerrado.",
                    "Cierra la mano con el pulgar al frente.", 1, False),
    "T": LetterInfo("T", "te", "Puño con el pulgar entre índice y medio.",
                    "Mete el pulgar entre los dedos y mantén el puño estable.", 2, False),
    "U": LetterInfo("U", "u", "Índice y medio juntos hacia arriba.",
                    "Mantén los dos dedos pegados.", 1, False),
    "V": LetterInfo("V", "uve", "Índice y medio separados en V.",
                    "Abre los dedos formando una V.", 1, False),
    "W": LetterInfo("W", "uve doble", "Índice, medio y anular extendidos.",
                    "Levanta tres dedos separados.", 1, False),
    "X": LetterInfo("X", "equis", "Índice doblado en gancho.",
                    "Dobla la punta del índice; revisa el movimiento de la lámina.", 3, True),
    "Y": LetterInfo("Y", "ye", "Pulgar y meñique extendidos.",
                    "Abre pulgar y meñique; recoge el resto.", 2, False),
    "Z": LetterInfo("Z", "zeta", "Índice extendido y traza una Z en el aire.",
                    "Dibuja la Z con el índice; la pose final es índice arriba.", 3, True),
}

# Nombres para la voz local. Se pronuncian como letras, no como palabras.
LETTER_NAMES: dict[str, str] = {
    "A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "efe",
    "G": "ge", "H": "hache", "I": "i", "J": "jota", "K": "ka", "L": "ele",
    "M": "eme", "N": "ene", "O": "o", "P": "pe", "Q": "cu", "R": "erre",
    "S": "ese", "T": "te", "U": "u", "V": "uve", "W": "uve doble",
    "X": "equis", "Y": "ye", "Z": "zeta", NEUTRAL_LABEL: "neutro",
}

# Etiquetas retiradas: se conservan en la normalización para poder detectarlas
# y descartarlas de datasets antiguos, pero ya no son válidas.
REMOVED_LABELS: frozenset[str] = frozenset({"Ñ", "LL", "RR"})


def normalize_label(value: str | None) -> str:
    """Normaliza una etiqueta: mayúsculas, sin espacios y con Ñ canónica.

    La Ñ se conserva para identificar datos antiguos y excluirlos al entrenar;
    ya no pertenece al vocabulario actual.
    """
    text = str(value or "").strip().upper().replace("N~", "Ñ")
    return text


def is_letter(value: str | None) -> bool:
    """Indica si la etiqueta es una letra del abecedario simplificado A–Z."""
    return normalize_label(value) in ALL_LETTERS


def is_valid_label(value: str | None) -> bool:
    """Indica si la etiqueta pertenece al vocabulario del proyecto."""
    return normalize_label(value) in VALID_LABELS


def letter_name(value: str | None) -> str:
    """Nombre oral de una letra, seguro para TTS."""
    return LETTER_NAMES.get(normalize_label(value), normalize_label(value).lower())


def letter_hud(value: str | None) -> str:
    """Representación para el HUD de OpenCV (sin caracteres especiales)."""
    return ascii_text(normalize_label(value))


def ascii_text(value: str | None) -> str:
    """Quita acentos y representa la Ñ antigua como N para OpenCV."""
    text = str(value or "").replace("Ñ", "N").replace("ñ", "n")
    text = unicodedata.normalize("NFD", text)
    return "".join(character for character in text if not unicodedata.combining(character))


def letter_hint(value: str | None) -> str:
    """Descripción corta de la seña."""
    info = LETTER_INFO.get(normalize_label(value))
    return info.hint if info else ""


def letter_tip(value: str | None) -> str:
    """Consejo de práctica de la seña."""
    info = LETTER_INFO.get(normalize_label(value))
    return info.tip if info else ""


def letter_difficulty(value: str | None) -> int:
    info = LETTER_INFO.get(normalize_label(value))
    return info.difficulty if info else 0


def is_dynamic(value: str | None) -> bool:
    info = LETTER_INFO.get(normalize_label(value))
    return bool(info.dynamic) if info else False


def sort_letters(values: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Ordena letras según el abecedario, dejando otras etiquetas al final."""
    order = {label: index for index, label in enumerate(ALPHABET)}
    return sorted(
        {normalize_label(value) for value in values},
        key=lambda value: (order.get(value, len(order)), value),
    )


def available_letters(classes: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Filtra las clases del modelo y las devuelve en orden del abecedario."""
    return sort_letters([value for value in classes if is_letter(value)])


def parse_letters(text: str) -> list[str]:
    """Convierte ``ABCD``, ``A,B,C`` o ``NEUTRO`` en una lista validada.

    Las etiquetas retiradas (Ñ, LL y RR) se rechazan con un mensaje explícito
    para no confundirlas con letras simples.
    """
    raw = str(text or "").replace(";", ",").strip()
    if not raw:
        return []
    if "," in raw:
        tokens = [token.strip() for token in raw.split(",") if token.strip()]
    else:
        token = raw.upper()
        if token in {"NEUTRO", *REMOVED_LABELS, "N~"}:
            tokens = [token]
        else:
            tokens = [character for character in token if not character.isspace()]

    letters: list[str] = []
    for token in tokens:
        label = normalize_label(token)
        if label not in VALID_LABELS:
            raise ValueError(
                f"Etiqueta desconocida o retirada: {token!r}. Usa A-Z o NEUTRO. "
                "La Ñ, LL y RR ya no forman parte del abecedario simplificado."
            )
        if label not in letters:
            letters.append(label)
    return sort_letters(letters)
