import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from amsg.nmdb import _cache_path, parse_nmdb_text


class TestNmdbCachePath(unittest.TestCase):
    def _path(self, **kwargs):
        return _cache_path(
            Path("data/cache/nmdb"),
            ["OULU", "JUNG"],
            datetime(2019, 1, 1),
            datetime(2019, 1, 8),
            "revori",
            **kwargs,
        )

    def test_default_params_keep_legacy_name(self):
        # The multi-gigabyte legacy cache was fetched with defaults;
        # its filenames must stay byte-identical (no tabchoice/yunits tag).
        name = self._path().name
        self.assertNotIn("__tab", name)
        self.assertNotIn("__yu", name)
        self.assertTrue(name.endswith("__revori.txt"), name)
        # Passing the defaults explicitly yields exactly the same name.
        self.assertEqual(
            name, self._path(tabchoice="ori", yunits=0).name
        )

    def test_nondefault_tabchoice_yunits_change_name(self):
        default = self._path().name
        self.assertNotEqual(self._path(tabchoice="rev").name, default)
        self.assertNotEqual(self._path(yunits=1).name, default)
        # And the tags are distinct from each other.
        self.assertNotEqual(
            self._path(tabchoice="rev").name, self._path(yunits=1).name
        )


class TestNmdbParsing(unittest.TestCase):
    def test_parse_nmdb_text(self):
        text = """
# comment line
JUNG OULU
2025-09-01 00:00:00;142.980;93.065
2025-09-01 00:01:00;143.000;bad
"""
        df = parse_nmdb_text(text)
        self.assertIn("Time", df.columns)
        self.assertIn("JUNG", df.columns)
        self.assertIn("OULU", df.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["Time"]))
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(df.loc[0, "JUNG"], 142.98)
        self.assertTrue(np.isnan(df.loc[1, "OULU"]))


if __name__ == "__main__":
    unittest.main()
