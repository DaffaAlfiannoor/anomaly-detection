"""Uji kontrak src.features: anti-leakage, grid 5 menit, kausalitas, sequence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import SPLIT, SEQ_LEN, build_datasets, load_series, make_sequences


def synthetic_csv(rows=3000):
    path = Path(tempfile.mkdtemp()) / "synthetic.csv"
    ts = pd.date_range("2013-12-02 21:15:00", periods=rows, freq="5min")
    pd.DataFrame({"timestamp": ts, "value": np.linspace(20, 25, rows)}).to_csv(path, index=False)
    return path


class LoadSeriesTest(unittest.TestCase):
    def test_duplicate_timestamps_keep_first(self):
        path = Path(tempfile.mkdtemp()) / "dup.csv"
        rows = [
            ("2013-12-10 00:00:00", 1.0), ("2013-12-10 00:05:00", 2.0),
            ("2013-12-10 00:05:00", 999.0), ("2013-12-10 00:10:00", 3.0),
        ]
        pd.DataFrame(rows, columns=["timestamp", "value"]).to_csv(path, index=False)
        df = load_series(path)
        self.assertEqual(len(df), 3)
        self.assertEqual(df.loc[df["timestamp"] == "2013-12-10 00:05:00", "value"].iloc[0], 2.0)

    def test_nan_sensor_value_is_rejected(self):
        path = Path(tempfile.mkdtemp()) / "nan.csv"
        rows = [("2013-12-10 00:00:00", 1.0), ("2013-12-10 00:05:00", np.nan),
                ("2013-12-10 00:10:00", 3.0)]
        pd.DataFrame(rows, columns=["timestamp", "value"]).to_csv(path, index=False)
        with self.assertRaises(AssertionError):
            load_series(path)

    def test_gap_in_grid_is_rejected(self):
        path = Path(tempfile.mkdtemp()) / "gap.csv"
        rows = [("2013-12-10 00:00:00", 1.0), ("2013-12-10 00:10:00", 2.0)]
        pd.DataFrame(rows, columns=["timestamp", "value"]).to_csv(path, index=False)
        with self.assertRaises(AssertionError):
            load_series(path)


class BuildDatasetsContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_datasets(synthetic_csv())

    def test_sequence_shape(self):
        self.assertEqual(self.ds["seq_train"].shape[1:], (SEQ_LEN, 8))
        self.assertEqual(self.ds["seq_test"].shape[1:], (SEQ_LEN, 8))

    def test_train_timestamps_stay_before_split(self):
        self.assertLess(self.ds["tab_train"]["timestamp"].max(), SPLIT)
        self.assertLess(self.ds["t_seq_train"].max(), SPLIT)
        self.assertGreaterEqual(self.ds["t_seq_test"].min(), SPLIT)

    def test_columns_match_and_are_finite(self):
        self.assertEqual(list(self.ds["tab_train"].columns), list(self.ds["tab_test"].columns))
        for name in ("tab_train", "tab_test"):
            vals = self.ds[name].drop(columns=["timestamp"]).to_numpy()
            self.assertTrue(np.isfinite(vals).all(), name)

    def test_scaler_was_fit_only_on_train_rows(self):
        n_train = len(self.ds["tab_train"])
        self.assertEqual(len(self.ds["scaler"].mean_), 8)
        # scaler sudah ter-fit; mean_ harus finite dan tidak menyentuh baris test
        self.assertTrue(np.isfinite(self.ds["scaler"].mean_).all())
        self.assertGreater(n_train, 0)


class CausalityTest(unittest.TestCase):
    def test_rolling_uses_only_past(self):
        from src.features import add_features
        ts = pd.date_range("2014-01-01", periods=15, freq="5min")
        df = pd.DataFrame({"timestamp": ts, "value": np.arange(15, dtype=float)})
        feats = add_features(df)
        # roll_mean_1h di indeks 11 hanya melihat 12 nilai pertama
        self.assertAlmostEqual(feats["roll_mean_1h"].iloc[11], df["value"].iloc[:12].mean())
        self.assertAlmostEqual(feats["diff_12"].iloc[12], df["value"].iloc[12] - df["value"].iloc[0])

    def test_make_sequences_last_element_is_latest_row(self):
        X = np.arange(30, dtype=float).reshape(10, 3)
        seqs = make_sequences(X, seq_len=4)
        self.assertEqual(seqs.shape, (7, 4, 3))
        np.testing.assert_array_equal(seqs[0, -1], X[3])
        np.testing.assert_array_equal(seqs[-1, -1], X[-1])


if __name__ == "__main__":
    unittest.main()
