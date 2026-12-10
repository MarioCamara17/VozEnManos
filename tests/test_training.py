import unittest

import pandas as pd

from vozenmanos.config import COLS
from vozenmanos.training import (
    TrainingError,
    build_evaluation_folds,
    model_factories,
    top_confusions,
)


def _dataframe(groups, classes=("NEUTRO", "A", "B")) -> pd.DataFrame:
    rows = []
    for group in groups:
        person, session = group.split("__")
        for label in classes:
            row = {"etiqueta": label, "persona": person, "sesion": session}
            row.update({col: 0.0 for col in COLS})
            rows.append(row)
    return pd.DataFrame(rows)


class TrainingTests(unittest.TestCase):
    def test_leave_one_group_out_with_three_sessions(self):
        df = _dataframe(["p01__s01", "p01__s02", "p01__s03"])
        strategy, folds = build_evaluation_folds(df)
        self.assertEqual(strategy, "leave_one_group_out")
        self.assertEqual(len(folds), 3)
        for fold in folds:
            self.assertEqual(len(fold.test_idx), 3)
            self.assertEqual(len(fold.train_idx), 6)
            self.assertNotIn(fold.group, df.iloc[fold.train_idx]["sesion"].values)

    def test_insufficient_groups_raise_clear_error(self):
        df = _dataframe(["p01__s01"])
        with self.assertRaises(TrainingError):
            build_evaluation_folds(df)

    def test_factories_have_expected_models(self):
        self.assertEqual(set(model_factories()), {"RandomForest", "MLP"})

    def test_top_confusions_ignores_correct_predictions(self):
        pairs = top_confusions(["A", "A", "B"], ["A", "B", "B"], ["A", "B"])
        self.assertEqual(pairs, [{"real": "A", "predicho": "B", "casos": 1}])


if __name__ == "__main__":
    unittest.main()
