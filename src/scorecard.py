#!/usr/bin/env python3
"""Append a scorecard row after writing a timestamped backup of the current file.

Schema columns:
  run, date, feature, metric, value_pct, numerator, denominator, basis

python src/scorecard.py --csv outputs/scorecard.csv --run v6 --date 2026-12-28 \\
    --feature identity --metric precision --value-pct 93.2 --numerator 41 \\
    --denominator 44 --basis ground_truth
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import shutil

COLUMNS = ("run", "date", "feature", "metric", "value_pct", "numerator", "denominator", "basis")


def validate_row(row):
    missing = [c for c in COLUMNS if c not in row or row[c] is None or str(row[c]) == ""]
    if missing:
        raise ValueError("scorecard row missing columns: " + ", ".join(missing))
    out = {c: row[c] for c in COLUMNS}
    out["value_pct"] = float(out["value_pct"])
    out["numerator"] = int(out["numerator"])
    out["denominator"] = int(out["denominator"])
    if out["denominator"] < 0 or out["numerator"] < 0:
        raise ValueError("numerator and denominator must be non-negative")
    return out


def backup_scorecard(path):
    """Copy the current scorecard to a timestamped sibling file. Returns the backup path or None."""
    if not os.path.exists(path):
        return None
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root, ext = os.path.splitext(path)
    backup = f"{root}.{ts}{ext or '.csv'}"
    shutil.copy2(path, backup)
    return backup


def read_scorecard(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return []
        missing = [c for c in COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError("scorecard header missing columns: " + ", ".join(missing))
        return [validate_row(row) for row in reader]


def append_scorecard(path, row, backup=True):
    """Validate row, back up the existing file, then append. Creates the file with a header if needed."""
    row = validate_row(row)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    backup = True  # scorecards are append-only: always back up before writing
    before = None
    if os.path.exists(path):
        with open(path, "rb") as f:
            before = f.read()
    backup_path = backup_scorecard(path) if backup else None
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        if new_file:
            writer.writeheader()
        writer.writerow({c: row[c] for c in COLUMNS})
    if before is not None:
        with open(path, "rb") as f:
            after = f.read()
        if not after.startswith(before):
            shutil.copy2(backup_path, path)
            raise RuntimeError("scorecard append changed earlier rows; restored from " + backup_path)
    return dict(path=path, backup=backup_path, row=row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--feature", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--value-pct", dest="value_pct", required=True, type=float)
    ap.add_argument("--numerator", required=True, type=int)
    ap.add_argument("--denominator", required=True, type=int)
    ap.add_argument("--basis", required=True)
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()
    result = append_scorecard(a.csv, dict(
        run=a.run, date=a.date, feature=a.feature, metric=a.metric, value_pct=a.value_pct,
        numerator=a.numerator, denominator=a.denominator, basis=a.basis,
    ), backup=not a.no_backup)
    print(result["path"] if not result["backup"] else f"{result['path']} backup={result['backup']}")


if __name__ == "__main__":
    main()
