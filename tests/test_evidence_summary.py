import csv
import tempfile
import unittest
from pathlib import Path

from amsg.evidence_summary import write_evidence_summary


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestEvidenceSummary(unittest.TestCase):
    def test_builds_expected_status_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            runs_dir.mkdir(parents=True, exist_ok=True)

            _write_csv(
                root / "holdout_review.csv",
                ["run_id", "event_id", "start", "end", "decision", "reason", "observed_artifact"],
                [
                    {
                        "run_id": "run_a",
                        "event_id": "e1",
                        "start": "2025-01-01T00:00:00+00:00",
                        "end": "2025-01-01T01:00:00+00:00",
                        "decision": "keep",
                        "reason": "ok",
                        "observed_artifact": "none",
                    },
                    {
                        "run_id": "run_b",
                        "event_id": "e2",
                        "start": "2025-01-01T00:00:00+00:00",
                        "end": "2025-01-01T01:00:00+00:00",
                        "decision": "reject",
                        "reason": "artifact",
                        "observed_artifact": "step",
                    },
                    {
                        "run_id": "run_c",
                        "event_id": "e3",
                        "start": "2025-01-01T00:00:00+00:00",
                        "end": "2025-01-01T01:00:00+00:00",
                        "decision": "keep",
                        "reason": "needs replication",
                        "observed_artifact": "none",
                    },
                ],
            )

            _write_csv(
                root / "replication_summary.csv",
                [
                    "event_id",
                    "window",
                    "config_variant",
                    "omni_run_id",
                    "geomag_run_id",
                    "holdout_count_q05",
                    "overlap_count",
                    "overlap_geomag_holdout",
                    "overlap_nmdb_quality",
                    "shift_verdict",
                    "shift_metrics",
                    "replicated",
                ],
                [
                    {
                        "event_id": "e1",
                        "window": "w",
                        "config_variant": "base",
                        "omni_run_id": "run_x",
                        "geomag_run_id": "run_y",
                        "holdout_count_q05": 1,
                        "overlap_count": 2,
                        "overlap_geomag_holdout": 1,
                        "overlap_nmdb_quality": 1,
                        "shift_verdict": "drop",
                        "shift_metrics": "[]",
                        "replicated": "yes",
                    },
                    {
                        "event_id": "e2",
                        "window": "w",
                        "config_variant": "base",
                        "omni_run_id": "run_x2",
                        "geomag_run_id": "run_y2",
                        "holdout_count_q05": 1,
                        "overlap_count": 1,
                        "overlap_geomag_holdout": 1,
                        "overlap_nmdb_quality": 1,
                        "shift_verdict": "no_drop",
                        "shift_metrics": "[]",
                        "replicated": "no",
                    },
                ],
            )

            _write_csv(
                runs_dir / "run_a" / "holdout_catalog.csv",
                ["event_id", "start", "end", "q_value"],
                [{"event_id": "e1", "start": "", "end": "", "q_value": "0.01"}],
            )
            _write_csv(
                runs_dir / "run_b" / "holdout_catalog.csv",
                ["event_id", "start", "end", "q_value"],
                [{"event_id": "e2", "start": "", "end": "", "q_value": "0.01"}],
            )
            _write_csv(
                runs_dir / "run_c" / "holdout_catalog.csv",
                ["event_id", "start", "end", "q_value"],
                [{"event_id": "e3", "start": "", "end": "", "q_value": "0.01"}],
            )

            overlap_fields = ["run_a", "event_id_a", "run_b", "event_id_b"]
            _write_csv(
                runs_dir / "overlaps_run_c__run_g_geomag_holdout.csv",
                overlap_fields,
                [
                    {
                        "run_a": "run_c",
                        "event_id_a": "e3",
                        "run_b": "run_g",
                        "event_id_b": "g1",
                    }
                ],
            )

            summary_json, _summary_csv, payload = write_evidence_summary(
                project_root=root,
                runs_dir=runs_dir,
                refresh=True,
            )

            self.assertTrue(summary_json.exists())
            self.assertEqual(payload["counts"]["replicated"], 1)
            self.assertEqual(payload["counts"]["candidate"], 1)
            self.assertEqual(payload["counts"]["rejected"], 1)


if __name__ == "__main__":
    unittest.main()
