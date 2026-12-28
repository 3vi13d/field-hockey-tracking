import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
RENDER = os.path.join(SRC, "render_overlay.py")


def _probe_audio(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=codec_type", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    return "audio" in (r.stdout or "")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestRenderKeepAudio(unittest.TestCase):
    def test_keep_audio_preserves_source_audio_stream(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "clip_q1.mp4")
            tracks = os.path.join(td, "tracks.json")
            out = os.path.join(td, "overlay.mp4")
            subprocess.check_call([
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=green:s=320x240:d=0.4:r=10",
                "-f", "lavfi", "-i", "sine=f=440:d=0.4",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", src,
            ])
            self.assertTrue(_probe_audio(src))
            json.dump({"frames": [{"win_frame": i, "tracks": [
                {"track_id": 1, "bbox": [40, 40, 80, 120], "team": "A", "conf": 0.9}
            ]} for i in range(4)]}, open(tracks, "w"))
            subprocess.check_call([
                sys.executable, RENDER, "--video", src, "--tracks", tracks, "--out", out,
                "--out-size", "320x240", "--preset", "ultrafast", "--keep-audio",
            ], cwd=SRC)
            self.assertTrue(os.path.exists(out))
            self.assertTrue(_probe_audio(out))


if __name__ == "__main__":
    unittest.main()
