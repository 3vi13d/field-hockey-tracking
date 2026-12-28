import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL = os.path.join(ROOT, "tools", "label_tool")
if TOOL not in sys.path:
    sys.path.insert(0, TOOL)

from serve import Config, bind_server, sha_file  # noqa: E402


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read(), r.headers.get_content_type()


def _post(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read().decode())


class TestLabelToolServer(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = self.td.name
        self.segments = os.path.join(root, "segments.json")
        self.balls = os.path.join(root, "ball_frames.json")
        with open(self.segments, "w") as f:
            json.dump({"segments": [{"id": "seg_01", "track_id": 1, "start": 0, "end": 10,
                                     "label_frames": [0, 5, 10]}]}, f)
        with open(self.balls, "w") as f:
            json.dump({"frames": [{"id": "ball_01", "frame": 4}]}, f)
        cache = os.path.join(root, "cache")
        os.makedirs(os.path.join(cache, "seg", "seg_01"))
        manifest = {
            "fps": 30.0,
            "width": 1920,
            "height": 1080,
            "team_label": "Team A",
            "segments": [{"id": "seg_01", "start": 0, "end": 10, "n_frames": 11,
                          "keys": [], "overview": "seg/seg_01/overview.jpg",
                          "overview_frame": 5, "seq": [], "seq_step": 1}],
            "ball": [{"id": "ball_01", "frame": 4, "frames": []}],
            "segments_file_sha256": sha_file(self.segments),
            "ball_file_sha256": sha_file(self.balls),
        }
        with open(os.path.join(cache, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        self.cfg = Config(
            root=root, segments=self.segments, ball_frames=self.balls,
            labels_dir=os.path.join(root, "labels"), cache_dir=cache,
            backups_dir=os.path.join(root, "backups"), port=18783, team_label="Team A",
        )
        self.srv, self.port = bind_server(self.cfg)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.td.cleanup()

    def test_index_and_manifest(self):
        status, body, ctype = _get(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Evaluation labelling", body)
        self.assertIn(b"team_a_outfield", body)
        self.assertNotIn(b"tam_outfield", body)
        status, body, _ = _get(self.base + "/api/manifest")
        self.assertEqual(status, 200)
        man = json.loads(body.decode())
        self.assertEqual(man["team_label"], "Team A")
        self.assertFalse(man["stale"])
        self.assertEqual(man["segments"][0]["id"], "seg_01")

    def test_save_label_writes_backup_on_overwrite(self):
        status, labels, _ = _get(self.base + "/api/labels")
        self.assertEqual(status, 200)
        payload = {
            "kind": "segment",
            "id": "seg_01",
            "label": {"shirt_number": "14", "unreadable": False, "team_a_outfield": True,
                      "one_person": True, "note": ""},
        }
        status, doc = _post(self.base + "/api/label", payload)
        self.assertEqual(status, 200)
        self.assertEqual(doc["doc"]["labels"]["seg_01"]["shirt_number"], "14")
        payload["label"]["shirt_number"] = "4"
        status, doc = _post(self.base + "/api/label", payload)
        self.assertEqual(status, 200)
        backups = os.listdir(self.cfg.backups_dir)
        self.assertTrue(backups)
        saved = json.load(open(self.cfg.segment_labels))
        self.assertEqual(saved["labels"]["seg_01"]["shirt_number"], "4")

    def test_rejects_unknown_id(self):
        req = urllib.request.Request(
            self.base + "/api/label",
            data=json.dumps({"kind": "segment", "id": "missing", "label": {}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
