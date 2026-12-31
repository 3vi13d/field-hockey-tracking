import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import sock_shoe_split as sss


class MissingFeaturesFailLoudly(unittest.TestCase):
    def test_unknown_game_raises(self):
        with self.assertRaises(FileNotFoundError):
            sss.apply("/tmp", "unknown", {"frames": []}, {"drawn": {}}, "/tmp/bands.npz")

    def test_missing_bands_raises(self):
        with self.assertRaises(FileNotFoundError):
            sss.apply("/tmp", "game_b_umpire", {"frames": []}, {"drawn": {}}, None)

    def test_missing_shoe_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            sss.apply("/tmp/issue36-no-such-root", "game_b", {"frames": []}, {"drawn": {}}, "/tmp/issue36-no-such-bands.npz")


if __name__ == "__main__":
    unittest.main()
