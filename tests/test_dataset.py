import csv
import tempfile
import unittest
from pathlib import Path

from vozenmanos.dataset import (
    EXPECTED_COLUMNS,
    DatasetError,
    SampleWriter,
    letter_progress,
    load_dataset,
    migrate_dataset,
    summarize,
    validate_identifier,
)


def _write_legacy(path: Path, rows: list[tuple[str, str, str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(EXPECTED_COLUMNS)
        for label, person, session, value in rows:
            writer.writerow([label, person, session, *([value] * 63)])


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "abecedario.csv"

    def tearDown(self):
        self.temp.cleanup()

    def test_write_read_and_append(self):
        with SampleWriter(self.path) as writer:
            writer.add("NEUTRO", "p01", "s01", [0.0] * 63)
            writer.add("A", "p01", "s01", [0.1] * 63)
        self.assertEqual(writer.saved, 2)

        with SampleWriter(self.path) as writer:
            writer.add("NEUTRO", "p02", "s02", [0.2] * 63)

        df = load_dataset(self.path)
        self.assertEqual(len(df), 3)
        summary = summarize(df)
        self.assertEqual(summary.total, 3)
        self.assertEqual(summary.by_class, {"A": 1, "NEUTRO": 2})
        self.assertEqual(summary.people, ["p01", "p02"])
        self.assertEqual(summary.sessions, ["s01", "s02"])
        self.assertEqual(summary.letters["A"], 1)
        self.assertEqual(summary.letters["B"], 0)
        self.assertIn("B", summary.missing_letters)

    def test_identifier_validation(self):
        self.assertEqual(validate_identifier("  p01  ", "persona"), "p01")
        with self.assertRaises(DatasetError):
            validate_identifier("", "persona")
        with self.assertRaises(DatasetError):
            validate_identifier("p,01", "persona")
        with self.assertRaises(DatasetError):
            validate_identifier("p\n01", "persona")

    def test_invalid_label_is_rejected(self):
        with SampleWriter(self.path) as writer:
            for label in ("HOLA", "Ñ", "LL", "RR"):
                with self.assertRaises(DatasetError):
                    writer.add(label, "p01", "s01", [0.0] * 63)

    def test_invalid_vector_size(self):
        with SampleWriter(self.path) as writer:
            with self.assertRaises(DatasetError):
                writer.add("A", "p01", "s01", [0.0] * 10)

    def test_existing_header_mismatch(self):
        self.path.write_text("foo,bar\n1,2\n", encoding="utf-8")
        with self.assertRaises(DatasetError):
            SampleWriter(self.path)

    def test_missing_dataset(self):
        with self.assertRaises(DatasetError):
            load_dataset(self.path)

    def test_non_numeric_coordinates(self):
        row = ["A", "p01", "s01", "abc"] + ["0.0"] * 62
        self.path.write_text(
            ",".join(EXPECTED_COLUMNS) + "\n" + ",".join(row) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(DatasetError):
            load_dataset(self.path)

    def test_summary_warns_about_single_person_and_small_class(self):
        with SampleWriter(self.path) as writer:
            writer.add("NEUTRO", "p01", "s01", [0.0] * 63)
            writer.add("A", "p01", "s01", [0.1] * 63)
        alerts = summarize(load_dataset(self.path)).warnings()
        self.assertTrue(any("una persona" in alert for alert in alerts))
        self.assertTrue(any("menos de 30 muestras" in alert for alert in alerts))
        self.assertTrue(any("Faltan" in alert for alert in alerts))

    def test_letter_progress_includes_empty_letters(self):
        with SampleWriter(self.path) as writer:
            writer.add("A", "p01", "s01", [0.0] * 63)
            writer.add("A", "p01", "s01", [0.1] * 63)
            writer.add("N", "p01", "s01", [0.2] * 63)
        progress = letter_progress(load_dataset(self.path))
        self.assertEqual(progress["A"], 2)
        self.assertEqual(progress["N"], 1)
        self.assertEqual(progress["Z"], 0)
        self.assertNotIn("NEUTRO", progress)

    def test_migrate_legacy_labels(self):
        source = Path(self.temp.name) / "muestras.csv"
        destination = Path(self.temp.name) / "abecedario.csv"
        _write_legacy(
            source,
            [
                ("PUNO_CERRADO", "p01", "s01", 0.0),
                ("INDICE_ARRIBA", "p01", "s01", 0.1),
                ("NEUTRO", "p01", "s01", 0.2),
                ("RAREZA", "p01", "s01", 0.3),
            ],
        )

        result = migrate_dataset(
            source,
            destination,
            {"PUNO_CERRADO": "A", "INDICE_ARRIBA": "D"},
        )
        self.assertEqual(result["escritas"], 3)
        self.assertEqual(result["por_clase"], {"A": 1, "D": 1, "NEUTRO": 1})
        self.assertEqual(result["descartadas"], {"RAREZA": 1})
        self.assertEqual(summarize(load_dataset(destination)).by_class,
                         {"A": 1, "D": 1, "NEUTRO": 1})

    def test_migration_does_not_overwrite_without_force(self):
        source = Path(self.temp.name) / "muestras.csv"
        destination = Path(self.temp.name) / "abecedario.csv"
        _write_legacy(source, [("PUNO_CERRADO", "p01", "s01", 0.0)])
        migrate_dataset(source, destination, {"PUNO_CERRADO": "A"})
        with self.assertRaises(DatasetError):
            migrate_dataset(source, destination, {"PUNO_CERRADO": "A"})
        result = migrate_dataset(source, destination, {"PUNO_CERRADO": "A"}, force=True)
        self.assertEqual(result["escritas"], 1)


if __name__ == "__main__":
    unittest.main()
