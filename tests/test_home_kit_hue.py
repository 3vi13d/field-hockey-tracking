import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import home_kit_hue as hk


def rows_for(home_ab, away_ab, n=40):
    rows = []
    for _ in range(n):
        rows.append([0, 1, 0, 0, 140, home_ab[0], home_ab[1], 0, 0, 0, 0, 0, 0])
        rows.append([0, 2, 1, 0, 220, away_ab[0], away_ab[1], 0, 0, 0, 0, 0, 0])
    return np.asarray(rows, float)


class HomeKitHueTest(unittest.TestCase):
    def setUp(self):
        self.model = hk.learn_shirt_chroma(rows_for((10, -7), (3, 5)))

    def test_sunlit_home_lower_shirt_restored(self):
        # bright, washed, but chroma still toward the learned home kit
        self.assertTrue(hk.should_restore("B", "B", (5, -13), (4, -3), (6, -8), self.model))

    def test_shadowed_home_lower_shirt_restored(self):
        self.assertTrue(hk.should_restore("B", "B", (6, -22), (3, -1), (-6, 8), self.model))

    def test_white_shirt_pink_socks_never_team_a(self):
        self.assertFalse(hk.should_restore("B", "B", (4, -20), (3, 4), (20, 6), self.model))
        self.assertTrue(hk.white_shirt_pink_socks((3, 4), (20, 6)))

    def test_away_shirt_stays_b(self):
        self.assertFalse(hk.should_restore("B", "B", (3, 6), (3, 5), (18, 4), self.model))

    def test_umpire_and_goalkeeper_stay(self):
        self.assertFalse(hk.should_restore("B", "umpire", (5, -20), (5, -12), (4, -8), self.model))
        self.assertFalse(hk.should_restore("B", "gk", (5, -20), (5, -12), (4, -8), self.model))

    def test_brightness_is_not_used(self):
        bright = rows_for((10, -7), (3, 5))
        dark = bright.copy()
        dark[:, 4] = 40
        a = hk.learn_shirt_chroma(bright)
        b = hk.learn_shirt_chroma(dark)
        np.testing.assert_allclose(a["axis"], b["axis"])

    def test_learned_axis_follows_the_game_kits(self):
        flipped = hk.learn_shirt_chroma(rows_for((3, 5), (10, -7)))
        self.assertTrue(hk.should_restore("B", "B", (2, 8), (3, 5), (4, 2), flipped))
        self.assertFalse(hk.should_restore("B", "B", (5, -13), (4, -3), (6, -8), flipped))

    def test_weak_home_lean_stays_b(self):
        self.assertFalse(hk.should_restore("B", "B", (5, -20), (4, -3), (6, -8), self.model, lower_share=0.10))


    def test_mixed_track_restores_only_home_stretch(self):
        # opposition stretch, then a clear home-kit stretch
        samples = [
            (10, np.array([3.0, 6.0])),
            (15, np.array([3.0, 5.0])),
            (20, np.array([4.0, -22.0])),
            (25, np.array([5.0, -24.0])),
            (30, np.array([6.0, -20.0])),
        ]
        kept = hk.home_stretches(samples, self.model)
        self.assertEqual(kept, [(16, 30)])
        self.assertFalse(hk.frame_in_stretches(10, kept, samples))
        self.assertTrue(hk.frame_in_stretches(25, kept, samples))

    def test_mixed_track_1594_opposition_start_stays_b(self):
        # game B 1594: opposition samples, a time gap, then the blue home stretch.
        # The last home sample is weak, and the blue frames sit just outside the samples.
        samples = [
            (9981, np.array([6.0, -16.0])),
            (9986, np.array([-1.0, 12.0])),
            (10009, np.array([16.0, -34.0])),
            (10014, np.array([10.0, -37.0])),
            (10019, np.array([12.0, -17.0])),
            (10024, np.array([7.0, 3.0])),
        ]
        kept = hk.home_stretches(samples, self.model)
        present = list(range(9981, 9989)) + list(range(10007, 10025))
        kept = hk.extend_stretches(kept, samples, present)
        self.assertEqual(kept, [(10007, 10024)])
        for fi in range(9981, 9989):
            self.assertFalse(hk.frame_in_stretches(fi, kept, samples))
        for fi in (10007, 10008, 10020, 10024):
            self.assertTrue(hk.frame_in_stretches(fi, kept, samples))

    def test_weak_sample_does_not_split_home_stretch(self):
        samples = [
            (100, np.array([8.0, -28.0])),
            (105, np.array([9.0, -30.0])),
            (110, np.array([5.0, -2.0])),
            (115, np.array([8.0, -26.0])),
            (120, np.array([9.0, -24.0])),
        ]
        kept = hk.home_stretches(samples, self.model)
        present = list(range(100, 121))
        kept = hk.extend_stretches(kept, samples, present)
        self.assertEqual(len(kept), 1)
        self.assertTrue(hk.frame_in_stretches(110, kept, samples))
        self.assertTrue(hk.frame_in_stretches(100, kept, samples))
        self.assertTrue(hk.frame_in_stretches(120, kept, samples))


    def test_short_b_gaps_on_home_segment_are_filled(self):
        samples = [
            (9515, np.array([3.0, 20.0])),
            (9520, np.array([4.0, 15.0])),
            (9525, np.array([5.0, 10.0])),
            (9532, np.array([10.0, -17.0])),
            (9545, np.array([8.0, -28.0])),
            (9550, np.array([8.0, -32.0])),
            (9661, np.array([14.0, -24.0])),
            (9666, np.array([7.0, 15.0])),
            (9691, np.array([5.0, 17.0])),
        ]
        kept = hk.home_stretches(samples, self.model)
        present = list(range(9515, 9694))
        kept = hk.extend_stretches(kept, samples, present)
        self.assertTrue(hk.frame_in_stretches(9530, kept, samples))
        self.assertTrue(hk.frame_in_stretches(9515, kept, samples))
        self.assertTrue(hk.frame_in_stretches(9691, kept, samples))


class SharedVideoPassTest(unittest.TestCase):
    def test_colour_and_jersey_share_one_sparse_video_pass(self):
        from unittest import mock
        import cv2

        opens = []
        seeks = []

        class Capture:
            def __init__(self, path):
                opens.append(path)
                self.pos = 0

            def set(self, prop, value):
                self.pos = int(value)
                seeks.append(self.pos)
                return True

            def grab(self):
                self.pos += 1
                return self.pos <= 1000

            def read(self):
                if self.pos >= 1000:
                    return False, None
                img = np.full((120, 100, 3), self.pos % 256, np.uint8)
                self.pos += 1
                return True, img

            def release(self):
                pass

        class OCR:
            def __init__(self, **kwargs):
                pass

            def __call__(self, crop, **kwargs):
                return [[None, "7", 0.99]], None

        obs = [(f, [20, 10, 80, 110]) for f in list(range(200, 230)) + list(range(700, 730))]
        cache = {}
        with mock.patch("cv2.VideoCapture", Capture), mock.patch("rapidocr_onnxruntime.RapidOCR", OCR):
            samples = hk.sample_tracks("video.mp4", {1: obs}, jersey_cache=cache)
            self.assertEqual([f for f, _ in samples[1]["low"]], [f for f, _ in obs[::hk.STEP]])
            self.assertEqual(len(cache), len(obs))
            self.assertEqual(opens, ["video.mp4"])
            self.assertEqual(seeks, [200, 700])
            T = {"frames": [{"win_frame": f, "tracks": [
                dict(track_id=1, team="A", kit_hue_from="B", conf=1, bbox=bb)]} for f, bb in obs]}
            restored = [dict(tid=1)]
            shared = hk.read_restored_jerseys(T, "video.mp4", restored, jersey_cache=cache)
            self.assertEqual(len(opens), 1)
            separate = hk.read_restored_jerseys(T, "video.mp4", restored)
            self.assertEqual(shared, separate)
            self.assertEqual(len(shared[1]), len(obs))
            self.assertEqual(cache, {})


class StoredHomeKitTest(unittest.TestCase):
    def setUp(self):
        import copy
        import pickle
        import tempfile
        from unittest import mock
        import cv2
        import home_kit_cache as hkc

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hkc = hkc
        p = lambda n: os.path.join(self.tmp.name, n)
        self.video, self.bands, self.cache = p("video.mp4"), p("bands.npz"), p("cache.pkl")
        with open(self.video, "wb") as f:
            f.write(b"original video")

        def ab(bgr):
            lab = cv2.cvtColor(np.array([[bgr]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0]
            return (float(lab[1]) - 128, float(lab[2]) - 128)

        home, away = ab((180, 60, 20)), ab((220, 220, 220))
        midway = tuple((x + y) / 2 for x, y in zip(home, away))
        np.savez(self.bands, rows=rows_for(midway, away))
        self.copy = copy.deepcopy
        self.T = {"frames": [
            {"win_frame": f, "tracks": [dict(track_id=1, team="B", conf=1, bbox=[20, 10, 80, 110])]}
            for f in range(30)]}

        def samples(video, chosen, model=None, jersey_cache=None):
            out = {}
            for tid, obs in chosen.items():
                out[tid] = dict(low=[(f, np.array(home)) for f, _ in obs[::hk.STEP]],
                                up=[np.array(home) for _ in obs[::hk.STEP]],
                                sock=[np.array(home) for _ in obs[::hk.STEP]])
            return out

        def decode(video, need, process):
            return [(f, process(f, np.zeros((120, 100, 3), np.uint8))) for f in sorted(need)]

        class OCR:
            def __init__(self, **kwargs):
                pass

            def __call__(self, crop, **kwargs):
                return [[None, "7", 0.99]], None

        direct = copy.deepcopy(self.T)
        with mock.patch.object(hk, "sample_tracks", samples), mock.patch.object(hk, "_decode", decode), \
                mock.patch("rapidocr_onnxruntime.RapidOCR", OCR):
            self.data = hkc.build(direct, self.video, self.bands, "game")
        self.direct = direct
        with open(self.cache, "wb") as f:
            pickle.dump(self.data, f)

    def load(self):
        s = self.hkc.Stored(self.cache)
        s.validate(self.video, self.bands, "game")
        return s

    def test_stored_input_matches_extraction_without_video_decoding(self):
        from unittest import mock
        s = self.load()
        T = self.copy(self.T)
        with mock.patch.object(hk, "_decode", side_effect=AssertionError("pipeline decoded video")), \
                mock.patch.object(hk, "sample_tracks", side_effect=AssertionError("pipeline sampled video")):
            restored = hk.restore_home_kit(T, self.video, self.bands, stored=s)
            reads = s.jersey_reads(T, restored)
        self.assertTrue(restored)
        self.assertEqual(T, self.direct)
        self.assertEqual(reads, self.data["jersey_reads"])
        self.assertTrue(reads[1])
        self.assertEqual(self.data["video_md5"], self.hkc.file_md5(self.video))
        self.assertIn("code_version", self.data)

    def test_stale_changed_or_missing_cache_is_refused(self):
        import pickle
        from unittest import mock

        original_stat = os.stat(self.video)
        with open(self.video, "wb") as f:
            f.write(b"changed video")
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "video fingerprint mismatch"):
            self.load()
        with open(self.video, "wb") as f:
            f.write(b"original video")
        os.utime(self.video, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

        with mock.patch.object(self.hkc, "code_md5", return_value="different"):
            with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "code changed"):
                self.load()

        s = self.load()
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "game mismatch"):
            s.validate(self.video, self.bands, "other game")

        T = self.copy(self.T)
        T["frames"][0]["tracks"][0]["bbox"][0] += 1
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "candidate tracks differ"):
            hk.restore_home_kit(T, self.video, self.bands, stored=s)

        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "jersey boxes differ"):
            s.jersey_reads(self.T, self.data["restored"])

        with open(self.bands, "ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "bands input mismatch"):
            self.load()

        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "file not found"):
            self.hkc.Stored(self.cache + ".missing")
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "no stored input"):
            self.hkc.resolve(self.tmp.name, None, [])


    def test_chain_config_selects_cache_and_pipeline_does_not_fully_hash_video(self):
        import json
        from unittest import mock
        cfg = os.path.join(self.tmp.name, "chain_config.json")
        with open(cfg, "w") as f:
            json.dump({"home_kit_cache": self.cache}, f)
        with mock.patch.dict(os.environ, {"FHT_NAME_KIT_CONFIG": cfg}):
            self.assertEqual(self.hkc.resolve(self.tmp.name, None, []), self.cache)

        original = self.hkc.file_md5

        def bands_only(path):
            if str(path) == self.video:
                raise AssertionError("pipeline fully hashed the source video")
            return original(path)

        with mock.patch.object(self.hkc, "file_md5", side_effect=bands_only):
            self.load()
        with open(self.video, "wb") as f:
            f.write(b"changed video")
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "video fingerprint mismatch"):
            self.load()

    def test_same_size_edited_video_is_refused(self):
        import pickle
        edge = self.hkc.VIDEO_EDGE_BYTES
        original = bytes(edge * 3)
        with open(self.video, "wb") as f:
            f.write(original)
        data = dict(self.data, video_md5=self.hkc.file_md5(self.video),
                    video_fingerprint=self.hkc.video_fingerprint(self.video))
        with open(self.cache, "wb") as f:
            pickle.dump(data, f)
        st = os.stat(self.video)
        self.load()

        cases = [
            ("middle", edge + edge // 2, False),
            ("beginning", 0, True),
            ("end", len(original) - 1, True),
        ]
        for name, offset, restore_mtime in cases:
            with self.subTest(location=name):
                with open(self.video, "r+b") as f:
                    f.seek(offset)
                    f.write(b"\x01")
                self.assertEqual(os.path.getsize(self.video), st.st_size)
                # Ensure a distinct modification time even on filesystems with coarse timestamps.
                mtime = st.st_mtime_ns if restore_mtime else st.st_mtime_ns + 1_000_000_000
                os.utime(self.video, ns=(st.st_atime_ns, mtime))
                with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "video fingerprint mismatch"):
                    self.load()
                with open(self.video, "r+b") as f:
                    f.seek(offset)
                    f.write(b"\x00")
                os.utime(self.video, ns=(st.st_atime_ns, st.st_mtime_ns))
                self.load()

        with open(self.video, "ab") as f:
            f.write(b"x")
        os.utime(self.video, ns=(st.st_atime_ns, st.st_mtime_ns))
        with self.assertRaisesRegex(self.hkc.HomeKitCacheError, "video fingerprint mismatch"):
            self.load()


if __name__ == "__main__":
    unittest.main()

