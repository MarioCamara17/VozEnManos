import random
import unittest

from vozenmanos.recognition import StabilityFilter
from vozenmanos.spelling import (
    LetterTyper,
    NameGame,
    PracticeGame,
    normalize_name,
)


class NameTests(unittest.TestCase):
    def test_normalize_name_converts_enye_to_n(self):
        self.assertEqual(normalize_name("  José María  "), "JOSEMARIA")
        self.assertEqual(normalize_name("Ñandú"), "NANDU")
        self.assertEqual(normalize_name("Ana-1"), "ANA")

    def test_name_game_advances_only_with_expected_letter(self):
        game = NameGame("ANA", available={"A", "N"})
        self.assertEqual(game.expected, "A")
        event = game.accept("A")
        self.assertEqual(event.kind, "correct")
        self.assertEqual(game.index, 1)
        self.assertEqual(game.expected, "N")

        event = game.accept("B")
        self.assertEqual(event.kind, "wrong")
        self.assertEqual(event.expected, "N")
        self.assertEqual(game.index, 1)
        self.assertEqual(game.mistakes, 1)

        self.assertEqual(game.accept("N").kind, "correct")
        event = game.accept("A")
        self.assertEqual(event.kind, "complete")
        self.assertTrue(game.complete)
        self.assertEqual(game.text, "ANA")
        self.assertEqual(game.progress, 1.0)

    def test_name_game_ignores_neutral_and_unknown_labels(self):
        game = NameGame("A", available={"A"})
        self.assertEqual(game.accept("NEUTRO").kind, "ignored")
        self.assertEqual(game.accept("PUNO_CERRADO").kind, "ignored")
        self.assertEqual(game.text, "")

    def test_free_mode_adds_letters(self):
        game = NameGame(available={"A", "B"})
        self.assertTrue(game.free)
        self.assertEqual(game.accept("A").kind, "added")
        self.assertEqual(game.accept("NEUTRO").kind, "ignored")
        self.assertEqual(game.accept("B").kind, "added")
        self.assertEqual(game.text, "AB")
        self.assertEqual(game.undo(), "B")
        self.assertEqual(game.text, "A")

    def test_missing_letters(self):
        game = NameGame("ANA", available={"A"})
        self.assertEqual(game.missing_letters, ["N"])


class PracticeTests(unittest.TestCase):
    def test_correct_and_wrong_answers_update_score(self):
        game = PracticeGame(["A", "B"], rng=random.Random(0))
        first = game.target
        self.assertIn(first, {"A", "B"})
        event = game.accept(first)
        self.assertEqual(event.kind, "correct")
        self.assertEqual(game.score, 10)
        self.assertEqual(game.streak, 1)
        self.assertNotEqual(game.target, first)

        wrong = "A" if game.target == "B" else "B"
        event = game.accept(wrong)
        self.assertEqual(event.kind, "wrong")
        self.assertEqual(game.mistakes, 1)
        self.assertEqual(game.streak, 0)
        self.assertEqual(game.score, 10)

    def test_empty_practice_game_is_unavailable(self):
        game = PracticeGame([])
        self.assertFalse(game.available)
        self.assertIsNone(game.target)
        self.assertEqual(game.accept("A").kind, "ignored")


class LetterTyperTests(unittest.TestCase):
    def _typer(self) -> LetterTyper:
        stability = StabilityFilter(threshold=0.8, duration=0.1, grace=0.1)
        return LetterTyper(stability, grace=0.1)

    def test_commits_once_per_stable_letter(self):
        typer = self._typer()
        self.assertIsNone(typer.update("A", 0.9, True, 0.0)[0])
        commit, state = typer.update("A", 0.9, True, 0.11)
        self.assertIsNotNone(commit)
        self.assertEqual(commit.label, "A")
        self.assertTrue(state.stable)
        self.assertIsNone(typer.update("A", 0.9, True, 0.2)[0])

    def test_neutral_resets_so_the_same_letter_can_repeat(self):
        typer = self._typer()
        typer.update("A", 0.9, True, 0.0)
        self.assertIsNotNone(typer.update("A", 0.9, True, 0.11)[0])

        typer.update("NEUTRO", 0.9, True, 0.22)
        self.assertIsNone(typer.update("NEUTRO", 0.9, True, 0.33)[0])

        typer.update("A", 0.9, True, 0.44)
        commit, _ = typer.update("A", 0.9, True, 0.55)
        self.assertIsNotNone(commit)
        self.assertEqual(commit.label, "A")

    def test_releasing_hand_resets_after_grace(self):
        typer = self._typer()
        typer.update("A", 0.9, True, 0.0)
        self.assertIsNotNone(typer.update("A", 0.9, True, 0.11)[0])

        typer.update(None, 0.0, False, 0.2)
        typer.update(None, 0.0, False, 0.31)

        typer.update("A", 0.9, True, 0.42)
        commit, _ = typer.update("A", 0.9, True, 0.53)
        self.assertIsNotNone(commit)


if __name__ == "__main__":
    unittest.main()
