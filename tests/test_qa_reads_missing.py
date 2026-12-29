"""propagated_name_conflict fails when the reads file is missing, and finds reads for nested tracks."""
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qa_checks as q

spec = importlib.util.spec_from_file_location("gate", ROOT / "src" / "pre_delivery_qa_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def test_missing_reads_fail():
    result = q.check_propagated_name_conflict({"frames": []}, None, None)
    assert result["status"] == "FAIL"
    assert "missing" in result["note"].lower()
    assert result["note"] != "no reads supplied"


def test_finds_reads_for_nested_and_flat_tracks():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "analysis"
        reads = root / "v4" / "ocr_A_reads_every_frame.json"
        reads.parent.mkdir(parents=True)
        reads.write_text("{}")
        nested = root / "v6_14_camera_pan" / "work" / "tracks.json"
        nested.parent.mkdir(parents=True)
        nested.write_text("{}")
        flat = root / "run_20261228_000000" / "tracks.json"
        flat.parent.mkdir(parents=True)
        flat.write_text("{}")
        assert Path(gate.find_reads_path(str(nested))).resolve() == reads.resolve()
        assert Path(gate.find_reads_path(str(flat))).resolve() == reads.resolve()
        assert Path(gate.find_reads_path(str(nested), str(reads))).resolve() == reads.resolve()
        assert gate.find_reads_path(str(nested), str(root / "nope.json")) is None
