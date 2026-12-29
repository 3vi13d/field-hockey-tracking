# Output write guard (GUARD.md)

For anyone running the field hockey pipeline, scorers or speed checks from an analysis root.

## Run folders

Every wired pipeline, scoring or speed run writes into its own new folder named `<stage>_YYYYMMDD_HHMMSS` in the analysis root. Earlier version folders are only read from. A stage reads an earlier stage's output from the same run folder when it is there, otherwise from the earlier version folder.

- A stage started on its own creates its own run folder.
- To continue an existing run, pass `--run-dir <folder>` or set `FHT_RUN_DIR`.
- The renderer and QA gates require `--out` to be inside the run folder. They check this before creating a run folder, so a refused write leaves no folder behind.
- Stages put the files named by their output arguments into the current run folder, keeping each file name.
- Speed harnesses create one `speed_*_<timestamp>` folder and put each timed repeat in its own `rep_NN` subfolder.

## Overwrite

A write to a file that already exists fails with `OutputGuardError`, and nothing is changed. To replace it on purpose, pass `--overwrite` (or set `FHT_OVERWRITE=1`). The old file is first copied to `<name>.bak_YYYYMMDD_HHMMSS`. A write outside the current run folder is always refused.

## scorecards.csv

`scorecards.csv` is append-only. `safe_output.append_scorecard_rows(csv, rows)` copies it to `scorecards.csv.bak_YYYYMMDD_HHMMSS`, appends the new rows, then checks that the old content is still an unchanged prefix. If the check fails, it restores the backup. `scorecard.py` always backs up before appending as well.

## Tests

`tests/test_safe_output.py`. Run with a Python that has pytest:

    python -m pytest tests/test_safe_output.py

## Frozen history

Older experiment scripts and history copies from earlier versions are frozen history and must not be run. This excludes the label tool servers and the active wired stages used by the current pipeline.
