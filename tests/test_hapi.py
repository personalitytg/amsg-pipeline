import unittest

import numpy as np
import pandas as pd

from amsg.hapi import parse_hapi_csv


class TestHapiParsing(unittest.TestCase):
    def test_parse_hapi_csv_no_header_and_fill(self):
        csv_text = (
            "2025-09-01T00:00:00Z,1.0,9999.99,5\n"
            "2025-09-01T00:01:00Z,2.0,4.5,99999\n"
        )
        parameters = ["Time", "BZ_GSM", "flow_speed", "SYM_H"]
        fill_map = {"flow_speed": 9999.99, "SYM_H": "99999"}

        df = parse_hapi_csv(csv_text, parameters, fill_map)

        self.assertEqual(len(df), 2)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["Time"]))
        self.assertTrue(np.isnan(df.loc[0, "flow_speed"]))
        self.assertTrue(np.isnan(df.loc[1, "SYM_H"]))
        self.assertIsInstance(df.loc[0, "BZ_GSM"], (float, np.floating))


if __name__ == "__main__":
    unittest.main()
