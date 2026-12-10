import unittest

from vozenmanos.letters import (
    ALPHABET,
    DYNAMIC_LETTERS,
    LETTER_INFO,
    ascii_text,
    available_letters,
    is_dynamic,
    is_letter,
    is_valid_label,
    letter_hint,
    letter_hud,
    letter_name,
    normalize_label,
    parse_letters,
    sort_letters,
)


class LetterTests(unittest.TestCase):
    def test_alphabet_has_26_unique_letters(self):
        self.assertEqual(len(ALPHABET), 26)
        self.assertEqual(len(set(ALPHABET)), 26)
        self.assertNotIn("Ñ", ALPHABET)
        self.assertNotIn("LL", ALPHABET)
        self.assertNotIn("RR", ALPHABET)

    def test_every_letter_has_metadata(self):
        for letter in ALPHABET:
            self.assertIn(letter, LETTER_INFO)
            self.assertTrue(letter_name(letter))
            self.assertTrue(letter_hint(letter))

    def test_normalization_and_validation(self):
        # La Ñ se conserva al normalizar para poder descartar datos antiguos.
        self.assertEqual(normalize_label(" ñ "), "Ñ")
        self.assertEqual(normalize_label("n~"), "Ñ")
        self.assertTrue(is_letter("a"))
        self.assertFalse(is_letter("LL"))
        self.assertFalse(is_letter("HOLA"))
        self.assertTrue(is_valid_label("NEUTRO"))
        self.assertFalse(is_valid_label("PUNO_CERRADO"))

    def test_parse_letters(self):
        self.assertEqual(parse_letters("ABCD"), ["A", "B", "C", "D"])
        self.assertEqual(parse_letters("A,B,C"), ["A", "B", "C"])
        self.assertEqual(parse_letters("NEUTRO"), ["NEUTRO"])
        self.assertEqual(parse_letters("A,NEUTRO,D"), ["A", "D", "NEUTRO"])
        self.assertEqual(parse_letters(""), [])
        for removed in ("LL", "RR", "Ñ", "n~", "A,B,C,LL"):
            with self.assertRaises(ValueError):
                parse_letters(removed)
        with self.assertRaises(ValueError):
            parse_letters("AB1")

    def test_sort_and_filter_available_letters(self):
        self.assertEqual(sort_letters(["Z", "A", "NEUTRO"]), ["A", "Z", "NEUTRO"])
        self.assertEqual(
            available_letters(["NEUTRO", "D", "A", "PUNO_CERRADO"]),
            ["A", "D"],
        )

    def test_hud_helpers(self):
        self.assertEqual(letter_hud("Ñ"), "N")
        self.assertEqual(ascii_text("JOSÉ ÑANDÚ"), "JOSE NANDU")
        self.assertEqual(letter_name("Ñ"), "ñ")

    def test_dynamic_letters(self):
        for letter in DYNAMIC_LETTERS:
            self.assertTrue(is_dynamic(letter))
        self.assertFalse(is_dynamic("A"))


if __name__ == "__main__":
    unittest.main()
