import tempfile
import unittest
from pathlib import Path

import numpy as np

from amsg.io import SeriesData
from amsg.pipeline import run_pipeline


class TestPairFilter(unittest.TestCase):
    def test_pair_valid_fraction_filter(self):
        values = np.array([np.nan] * 180 + list(range(20)), dtype=float)
        timestamps = np.arange(values.size)

        series_a = SeriesData(
            source_id="a",
            domain_id="d1",
            timestamps=timestamps,
            values=values,
            quality=None,
            path=None,
        )
        series_b = SeriesData(
            source_id="b",
            domain_id="d2",
            timestamps=timestamps,
            values=values,
            quality=None,
            path=None,
        )

        config = {
            "seed": 1,
            "bins": 8,
            "window_sizes": [200],
            "step_size": 200,
            "top_p": 1.0,
            "shift_d": 0,
            "null_shifts_count": 0,
            "null_shift_min": 0,
            "merge_gap_minutes": 30,
            "min_pair_valid_fraction": 0.9,
            "min_pair_tokens": 1,
            "compress_level": 9,
            "missing_token": 255,
            "min_valid_fraction": 0.0,
            "freq": None,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            results = run_pipeline([series_a, series_b], config, run_dir)

        self.assertEqual(len(results), 0)


if __name__ == "__main__":
    unittest.main()
