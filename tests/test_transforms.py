import math
import unittest

import numpy as np
import pandas as pd

from amsg.time_utils import apply_time_offset
from amsg.transforms import log_return


class TestTransforms(unittest.TestCase):
    def test_log_return(self):
        values = np.array([100.0, 101.0, 99.0], dtype=float)
        output = log_return(values)
        self.assertTrue(math.isnan(output[0]))
        self.assertAlmostEqual(output[1], math.log(101.0 / 100.0), places=6)
        self.assertAlmostEqual(output[2], math.log(99.0 / 101.0), places=6)

    def test_time_offset(self):
        times = pd.to_datetime(
            ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z", "2025-01-01T02:00:00Z"],
            utc=True,
        ).to_numpy()
        shifted = apply_time_offset(times, "+1d")
        shifted_dt = pd.to_datetime(shifted, utc=True)
        self.assertEqual(shifted_dt[0], pd.Timestamp("2025-01-02T00:00:00Z"))
        self.assertEqual(shifted_dt[1], pd.Timestamp("2025-01-02T01:00:00Z"))
        self.assertEqual(shifted_dt[2], pd.Timestamp("2025-01-02T02:00:00Z"))


if __name__ == "__main__":
    unittest.main()
