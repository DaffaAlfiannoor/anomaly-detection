import unittest
import numpy as np
from src.lstm_eval import chrono_split_with_gap, lstm_threshold, mae_per_sequence

class MaePerSequenceTest(unittest.TestCase):
    def test_one_score_per_sequence(self):
        x = np.zeros((3, 24, 8))
        recon = np.ones((3, 24, 8))          # semua elemen selisih 1
        scores = mae_per_sequence(x, recon)
        self.assertEqual(scores.shape, (3,))
        np.testing.assert_allclose(scores, [1.0, 1.0, 1.0])

    def test_partial_error_is_averaged_over_all_elements(self):
        x = np.zeros((1, 2, 2))
        recon = np.array([[[1.0, 3.0], [5.0, 7.0]]])   # mean |err| = (1+3+5+7)/4 = 4
        np.testing.assert_allclose(mae_per_sequence(x, recon), [4.0])


class LstmThresholdTest(unittest.TestCase):
    def test_mean_plus_three_std(self):
        train_mae = np.array([1.0, 2.0, 3.0])   # mean=2, std populasi≈0.816
        expected = 2.0 + 3 * train_mae.std()     # numpy default: ddof=0
        self.assertAlmostEqual(lstm_threshold(train_mae), expected)

    def test_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            lstm_threshold(np.array([]))


class ChronoSplitTest(unittest.TestCase):
    def test_no_overlap_and_chronological(self):
        seqs = np.arange(1000).reshape(1000, 1, 1) * 1.0  # nilai = indeks urut
        train, val = chrono_split_with_gap(seqs, seq_len=24, val_fraction=0.10)
        self.assertEqual(len(val), 100)                    # validasi = 100 sequence terakhir
        self.assertEqual(train[-1, 0, 0], 1000 - 100 - 23 - 1)  # = 876
        self.assertEqual(val[0, 0, 0], 900)

    def test_too_few_sequences_raise(self):
        # n=20: n_val=2, cut = 20-2-23 < 0 -> split tidak mungkin
        with self.assertRaises(ValueError):
            chrono_split_with_gap(np.zeros((20, 24, 8)), seq_len=24)