import csv
import os
import sys
import tempfile
import unittest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from scorecard import COLUMNS, append_scorecard, read_scorecard, validate_row


class TestScorecard(unittest.TestCase):
    def test_schema_columns(self):
        self.assertEqual(
            COLUMNS,
            ("run", "date", "feature", "metric", "value_pct", "numerator", "denominator", "basis"),
        )

    def test_append_creates_header_and_backup_before_second_write(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "scorecard.csv")
            row1 = dict(run="clip_q1", date="2026-12-27", feature="ball", metric="precision",
                        value_pct=93.2, numerator=41, denominator=44, basis="ground_truth")
            first = append_scorecard(path, row1)
            self.assertIsNone(first["backup"])
            rows = read_scorecard(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["numerator"], 41)

            row2 = dict(run="clip_q1", date="2026-12-28", feature="identity", metric="precision",
                        value_pct=90.0, numerator=18, denominator=20, basis="ground_truth")
            second = append_scorecard(path, row2)
            self.assertIsNotNone(second["backup"])
            self.assertTrue(os.path.exists(second["backup"]))
            with open(second["backup"], newline="") as f:
                backup_rows = list(csv.DictReader(f))
            self.assertEqual(len(backup_rows), 1)
            self.assertEqual(backup_rows[0]["metric"], "precision")
            rows = read_scorecard(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["feature"], "identity")

    def test_rejects_missing_column(self):
        with self.assertRaises(ValueError):
            validate_row(dict(run="clip_q1", date="2026-12-27", feature="ball", metric="precision"))

    def test_sample_schema_file_matches(self):
        sample = os.path.join(os.path.dirname(__file__), "..", "configs", "scorecards_schema_sample.csv")
        rows = read_scorecard(sample)
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(rows[0]["basis"], "ground_truth")


if __name__ == "__main__":
    unittest.main()
