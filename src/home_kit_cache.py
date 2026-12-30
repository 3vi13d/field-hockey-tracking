"""Stored colour samples and jersey reads for the home-kit restoration stage."""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

FORMAT = 1


class HomeKitCacheError(RuntimeError):
    pass


def fail(message):
    raise HomeKitCacheError(f"home-kit cache: {message}. Run extract_home_kit.py to create a new cache.")


def file_md5(path):
    h = hashlib.md5()
    buf = bytearray(8 * 1024 * 1024)
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(view[:n])
    return h.hexdigest()


def fingerprint(value):
    return hashlib.md5(repr(value).encode("utf-8")).hexdigest()


def code_md5():
    here = Path(__file__).resolve().parent
    h = hashlib.md5()
    for name in ("home_kit_hue.py", "home_kit_cache.py"):
        h.update(name.encode("utf-8") + b"\0")
        h.update((here / name).read_bytes())
    return h.hexdigest()


def code_version():
    here = Path(__file__).resolve().parent
    manifest = here.parent / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        if data.get("commit"):
            return str(data["commit"])
    try:
        p = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True)
        if p.returncode == 0:
            dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--",
                                    "home_kit_hue.py", "home_kit_cache.py", "extract_home_kit.py"],
                                   capture_output=True, text=True)
            return p.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        pass
    return "unversioned"


def jersey_requests(T, restored):
    import home_kit_hue as hk
    ids = {int(r["tid"]) for r in restored or []}
    requests = []
    for fr in T["frames"]:
        for t in fr["tracks"]:
            if t["track_id"] in ids and t.get("team") == "A" and t.get("kit_hue_from") == "B" and hk._visible(t):
                bb = t["bbox"]
                if bb[3] - bb[1] >= 60:
                    requests.append((fr["win_frame"], t["track_id"], list(bb)))
    return requests


def resolve(root, path, configs):
    paths = []
    if path:
        paths.append(path)
    else:
        all_configs = list(configs)
        chain_cfg = os.environ.get("FHT_NAME_KIT_CONFIG")
        if chain_cfg and os.path.isfile(chain_cfg):
            all_configs.append(chain_cfg)
        for cfg in all_configs:
            if cfg:
                with open(cfg) as f:
                    value = json.load(f).get("home_kit_cache")
                if value:
                    paths.append(value)
    resolved = list(dict.fromkeys(os.path.abspath(p if os.path.isabs(p) else os.path.join(root, p)) for p in paths))
    if not resolved:
        fail("no stored input was specified (--home-kit-cache or game config home_kit_cache)")
    if len(resolved) != 1:
        fail(f"game configs specify different files: {resolved}")
    return resolved[0]



_early = {}


def start_early(path):
    """Start verifying the stored source video while earlier pipeline stages run."""
    try:
        stored = Stored(path)
        video = stored.data.get("video")
        if not video:
            return
    except HomeKitCacheError:
        return  # The home-kit stage loads the same file and raises the error.

    from concurrent.futures import Future
    future = Future()

    def run():
        try:
            if sys.platform == "darwin" and os.path.isfile("/sbin/md5"):
                p = subprocess.run(["/sbin/md5", "-q", str(video)], capture_output=True, text=True, check=True)
                future.set_result(p.stdout.strip())
            else:
                future.set_result(file_md5(video))
        except BaseException as e:
            future.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    _early[os.path.abspath(path)] = (stored, video, future)


class _EarlyHash:
    def __init__(self, future):
        self.future = future

    def result(self):
        return self.future.result()


class Stored:
    def __init__(self, path):
        self.path = str(path)
        if not os.path.isfile(self.path):
            fail(f"file not found: {self.path}")
        try:
            with open(self.path, "rb") as f:
                self.data = pickle.load(f)
        except Exception as e:
            raise HomeKitCacheError(f"home-kit cache: cannot read {self.path}: {e}. Run extract_home_kit.py to create a new cache.") from e
        if not isinstance(self.data, dict) or self.data.get("format") != FORMAT:
            fail(f"unsupported format in {self.path}")
        required = ("video_md5", "code_version", "code_md5", "bands_md5", "tracks_md5",
                    "colour_samples", "jersey_requests_md5", "restored", "jersey_reads", "game")
        missing = [k for k in required if k not in self.data]
        if missing:
            fail(f"missing fields {missing} in {self.path}")

    def validate(self, video, bands, game, video_hash=None):
        d = self.data
        if d["game"] != game:
            fail(f"game mismatch: cache is {d['game']!r}, current game is {game!r}")
        if d["code_md5"] != code_md5():
            fail(f"code changed since cache was extracted (cache code version {d['code_version']})")
        if not video or not os.path.isfile(video):
            fail(f"source video not found: {video}")
        actual = video_hash.result() if video_hash is not None else file_md5(video)
        if d["video_md5"] != actual:
            fail(f"source video md5 mismatch for {video}")
        if not bands or not os.path.isfile(bands) or d["bands_md5"] != file_md5(bands):
            fail(f"bands input mismatch for {bands}")

    def check_tracks(self, chosen):
        if self.data["tracks_md5"] != fingerprint(chosen):
            fail("candidate tracks differ from those used for extraction")

    def jersey_reads(self, T, restored):
        if self.data["restored"] != restored or self.data["jersey_requests_md5"] != fingerprint(jersey_requests(T, restored)):
            fail("restored jersey boxes differ from those used for extraction")
        return self.data["jersey_reads"]


def finish(T, video, bands, game, restored, capture, reads, before):
    video_md5, bands_md5 = before
    if "chosen" not in capture:
        fail("cannot extract: no colour model or source video")
    if file_md5(video) != video_md5 or file_md5(bands) != bands_md5:
        fail("source inputs changed during extraction")
    return dict(format=FORMAT, game=game, video=os.path.abspath(video), video_md5=video_md5,
                code_version=code_version(), code_md5=code_md5(),
                bands_md5=bands_md5, tracks_md5=fingerprint(capture["chosen"]),
                colour_samples=capture["colour_samples"],
                restored=restored, jersey_requests_md5=fingerprint(jersey_requests(T, restored)),
                jersey_reads=reads)


def build(T, video, bands, game):
    import home_kit_hue as hk
    before = (file_md5(video), file_md5(bands))
    capture, crops = {}, {}
    restored = hk.restore_home_kit(T, video, bands, jersey_cache=crops, capture=capture)
    reads = hk.read_restored_jerseys(T, video, restored, jersey_cache=crops)
    return finish(T, video, bands, game, restored, capture, reads, before)
