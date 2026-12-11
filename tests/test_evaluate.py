"""Uji helper evaluasi baseline: persistence, episode, lead time, merge config."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluate import (
    WINDOW_KEY,
    alert_episodes,
    lead_time,
    load_windows,
    merge_config,
    score_windows,
    warning_active,
)


def base(ts):
    return pd.Series(0.0, index=pd.DatetimeIndex(ts))


class PersistenceTest(unittest.TestCase):
    def setUp(self):
        self.ts = pd.date_range("2014-01-01", periods=6, freq="5min")

    def test_needs_three_consecutive_exceedances(self):
        score = base(self.ts)
        score.iloc[[0, 1, 3, 4, 5]] = 2.0  # dua pertama, jeda di indeks 2, lalu tiga berturut
        active = warning_active(score, threshold=1.0, points=3)
        self.assertEqual(active.tolist(), [False, False, False, False, False, True])

    def test_two_points_is_not_an_alert(self):
        score = base(self.ts)
        score.iloc[[2, 3]] = 2.0
        self.assertEqual(warning_active(score, threshold=1.0, points=3).sum(), 0)


class EpisodeTest(unittest.TestCase):
    def test_one_row_per_warning_episode(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        active = pd.Series(
            [False, False, True, True, False, True, True, True, False, False], index=ts
        )
        episodes = alert_episodes(active)
        self.assertEqual(len(episodes), 2)
        self.assertEqual(episodes.iloc[0]["alert_start"], ts[2])
        self.assertEqual(episodes.iloc[0]["alert_end"], ts[3])
        self.assertEqual(episodes.iloc[0]["n_points"], 2)
        self.assertEqual(episodes.iloc[1]["alert_start"], ts[5])
        self.assertEqual(episodes.iloc[1]["alert_end"], ts[7])


class LeadTimeTest(unittest.TestCase):
    def test_uses_temperature_peak_not_window_end(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        value = pd.Series(0.0, index=ts)
        value.iloc[2] = 99.0  # puncak suhu
        episodes = pd.DataFrame({"alert_start": [ts[5]], "alert_end": [ts[5]]})
        peak, lead = lead_time(episodes, ts[0], ts[9], value)
        self.assertEqual(peak, ts[2])
        self.assertEqual(lead, ts[2] - ts[5])  # warning terlambat: negatif (-15 menit)

    def test_positive_when_warning_before_peak(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        value = pd.Series(0.0, index=ts)
        value.iloc[7] = 99.0
        episodes = pd.DataFrame({"alert_start": [ts[3]], "alert_end": [ts[3]]})
        _, lead = lead_time(episodes, ts[0], ts[9], value)
        self.assertEqual(lead, ts[7] - ts[3])  # warning 20 menit sebelum puncak

    def test_episode_spanning_into_window_is_detected(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        value = pd.Series(0.0, index=ts)
        value.iloc[8] = 99.0
        episodes = pd.DataFrame({
            "alert_start": [ts[2]],
            "alert_end": [ts[6]],
        })
        peak, lead = lead_time(episodes, ts[5], ts[9], value)
        self.assertEqual(peak, ts[8])
        # episode mulai sebelum window; waktu efektif = window_start
        self.assertEqual(lead, ts[8] - ts[5])

    def test_no_warning_inside_window(self):
        ts = pd.date_range("2014-01-01", periods=3, freq="5min")
        value = pd.Series([1.0, 2.0, 3.0], index=ts)
        episodes = pd.DataFrame({
            "alert_start": [ts[2] + pd.Timedelta("5min")],
            "alert_end": [ts[2] + pd.Timedelta("5min")],
        })
        peak, lead = lead_time(episodes, ts[0], ts[2], value)
        self.assertEqual(peak, ts[2])
        self.assertIsNone(lead)

    def test_unrecognized_anchor_fails_loudly(self):
        ts = pd.date_range("2014-01-01", periods=2, freq="5min")
        with self.assertRaises(ValueError):
            lead_time(pd.DataFrame({"alert_start": [], "alert_end": []}), ts[0], ts[1],
                      pd.Series([1.0, 2.0], index=ts), window_peak="window_end")


class ScoreWindowsTest(unittest.TestCase):
    def test_metric_denominators(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        score = base(ts)
        score.iloc[2:5] = 2.0  # satu episode di window
        _, episodes, _, recall, far = score_windows(
            score, threshold=1.0, points=3, windows=[(ts[0], ts[4])]
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(recall, 1.0)
        self.assertAlmostEqual(far, 0.0)  # semua aktif di dalam window

    def test_far_uses_points_outside_windows(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        score = base(ts)
        score.iloc[6:9] = 2.0  # episode di luar window
        _, _, _, recall, far = score_windows(
            score, threshold=1.0, points=3, windows=[(ts[0], ts[4])]
        )
        self.assertEqual(recall, 0.0)
        self.assertAlmostEqual(far, 2 / 10)  # 2 titik aktif / 10 titik di luar window

    def test_episode_that_spans_into_window_counts_as_detected(self):
        ts = pd.date_range("2014-01-01", periods=10, freq="5min")
        score = base(ts)
        score.iloc[3:6] = 2.0  # episode aktif ts[5] saja (butuh 3 titik berturut)
        _, episodes, table, recall, _ = score_windows(
            score, threshold=1.0, points=3, windows=[(ts[4], ts[9])]
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(table.iloc[0]["n_alert"], 1)
        self.assertEqual(recall, 1.0)


class WindowSourceTest(unittest.TestCase):
    def test_loads_keyed_windows_from_json(self):
        path = Path(tempfile.mkdtemp()) / "w.json"
        path.write_text(json.dumps({WINDOW_KEY: [["2014-01-01 00:00:00", "2014-01-01 01:00:00"]]}))
        windows = load_windows(path)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0][0], pd.Timestamp("2014-01-01 00:00:00"))


class MergeConfigTest(unittest.TestCase):
    def test_does_not_clobber_other_model_sections(self):
        models = Path(tempfile.mkdtemp())
        merge_config(models, "iforest", {"iforest_threshold": 0.6, "persistence_points": 3})
        merge_config(models, "lstm", {"lstm_threshold": 1.2})
        data = json.loads((models / "config.json").read_text())
        self.assertEqual(data["iforest"]["iforest_threshold"], 0.6)
        self.assertEqual(data["lstm"]["lstm_threshold"], 1.2)
        self.assertIn("split_timestamp", data)


if __name__ == "__main__":
    unittest.main()
