import tempfile
import unittest

import numpy as np
import pandas as pd
from pathlib import Path

from amsg.io import SeriesData
from amsg.pipeline import run_pipeline


class TestBaselineNovelty(unittest.TestCase):
    def test_rare_pattern_scores_higher(self):
        rng = np.random.RandomState(0)
        length = 200
        window_size = 50

        timestamps = pd.date_range(
            "2025-01-01", periods=length, freq="min", tz="UTC"
        ).to_numpy()

        series_a = rng.normal(0.0, 1.0, length)
        series_b = rng.normal(0.0, 1.0, length)

        pattern = np.ones(window_size, dtype=float) * 5.0
        series_a[-window_size:] = pattern
        series_b[-window_size:] = pattern

        sources = [
            SeriesData(
                source_id="a",
                domain_id="d1",
                timestamps=timestamps,
                values=series_a,
                quality=None,
                path=None,
            ),
            SeriesData(
                source_id="b",
                domain_id="d2",
                timestamps=timestamps,
                values=series_b,
                quality=None,
                path=None,
            ),
        ]

        config = {
            "seed": 0,
            "bins": 8,
            "freq": "1min",
            "window_sizes": [window_size],
            "step_size": window_size,
            "top_p": 1.0,
            "shift_d": 0,
            "null_shifts_count": 0,
            "null_shift_min": 0,
            "merge_gap_minutes": 0,
            "min_pair_valid_fraction": 0.0,
            "min_pair_tokens": 1,
            "orphan_partner_k": 1,
            "compress_level": 9,
            "missing_token": 255,
            "min_valid_fraction": 0.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            results, events = run_pipeline(sources, config, run_dir, return_events=True)
        self.assertTrue(events)

        events_sorted = sorted(events, key=lambda evt: evt.event_score, reverse=True)
        top_event = events_sorted[0]

        expected_start = pd.Timestamp(timestamps[-window_size])
        target_event = None
        for event in events:
            if pd.Timestamp(event.event_start) == expected_start:
                target_event = event
                break

        self.assertIsNotNone(target_event)
        self.assertGreater(target_event.event_score, 0.0)
        self.assertEqual(top_event.event_score, target_event.event_score)


if __name__ == "__main__":
    unittest.main()
