import unittest

import numpy as np

from amsg.surprise import mutual_surprise
from amsg.tokenize import quantile_edges, tokenize_window


class TestAMSG(unittest.TestCase):
    def _tokens_for_window(self, values, start, size, bins=8, missing_token=255):
        global_edges = quantile_edges(values, bins)
        window = values[start : start + size]
        return tokenize_window(window, global_edges, bins, missing_token)

    def test_mutual_surprise_increases_with_shared_pattern(self):
        rng = np.random.RandomState(0)
        length = 400
        size = 64
        event_start = 200

        series_a = rng.normal(0.0, 1.0, length)
        series_b = rng.normal(0.0, 1.0, length)

        pattern = np.sin(np.linspace(0, 4 * np.pi, size)) * 3.0
        series_a[event_start : event_start + size] += pattern
        series_b[event_start : event_start + size] += pattern

        tokens_event_a = self._tokens_for_window(series_a, event_start, size)
        tokens_event_b = self._tokens_for_window(series_b, event_start, size)
        noise_starts = [0, 40, 80, 120, 320]
        noise_scores = []
        for start in noise_starts:
            tokens_noise_a = self._tokens_for_window(series_a, start, size)
            tokens_noise_b = self._tokens_for_window(series_b, start, size)
            nms_noise, _, _, _ = mutual_surprise(
                tokens_noise_a, tokens_noise_b, shift_d=2, level=9, missing_token=255
            )
            noise_scores.append(nms_noise)

        nms_event, _, _, _ = mutual_surprise(
            tokens_event_a, tokens_event_b, shift_d=2, level=9, missing_token=255
        )
        self.assertGreater(nms_event, float(np.median(noise_scores)))

    def test_invariance_with_scale_shift_and_smoothing(self):
        rng = np.random.RandomState(1)
        length = 500
        size = 80
        event_start = 220

        series_a = rng.normal(0.0, 1.0, length)
        series_b = rng.normal(0.0, 1.0, length)

        pattern = np.sin(np.linspace(0, 5 * np.pi, size)) * 2.4
        series_a[event_start : event_start + size] += pattern
        series_b[event_start : event_start + size] += pattern

        series_b = series_b * 1.7 + 2.5
        kernel = np.ones(3) / 3
        series_b = np.convolve(series_b, kernel, mode="same")

        tokens_event_a = self._tokens_for_window(series_a, event_start, size)
        tokens_event_b = self._tokens_for_window(series_b, event_start, size)
        noise_starts = [0, 60, 120, 300, 380]
        noise_scores = []
        for start in noise_starts:
            tokens_noise_a = self._tokens_for_window(series_a, start, size)
            tokens_noise_b = self._tokens_for_window(series_b, start, size)
            nms_noise, _, _, _ = mutual_surprise(
                tokens_noise_a, tokens_noise_b, shift_d=2, level=9, missing_token=255
            )
            noise_scores.append(nms_noise)

        nms_event, _, _, _ = mutual_surprise(
            tokens_event_a, tokens_event_b, shift_d=2, level=9, missing_token=255
        )
        self.assertGreater(nms_event, float(np.median(noise_scores)))


if __name__ == "__main__":
    unittest.main()
