import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ocr_confusion import cache_reads, map_yy_to_four

def roster_accepts(text, roster):
    return str(text).isdigit() and len(str(text)) == 2 and str(text) in roster


class YyToFourTests(unittest.TestCase):
    roster = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "13", "14", "15", "16", "17", "19", "20", "21", "22", "23", "24"}

    def test_digit_reads_unchanged(self):
        self.assertEqual(map_yy_to_four("14", 0.714), ("14", 0.714))

    def test_one_y_maps_to_four_and_keeps_confidence(self):
        self.assertEqual(map_yy_to_four("1Y", 0.857), ("14", 0.857))
        self.assertEqual(map_yy_to_four("1y", 0.758), ("14", 0.758))
        self.assertEqual(map_yy_to_four("Y2", 0.6), ("42", 0.6))

    def test_seven_y_becomes_74_and_is_rejected_off_roster(self):
        mapped = map_yy_to_four("7y", 0.756)
        self.assertEqual(mapped, ("74", 0.756))
        self.assertFalse(roster_accepts(mapped[0], self.roster))
        self.assertTrue(roster_accepts("14", self.roster))

    def test_other_non_digit_is_not_mapped(self):
        self.assertIsNone(map_yy_to_four("1H", 0.8))
        self.assertIsNone(map_yy_to_four("2G", 0.7))

    def test_two_letters_and_single_character_are_not_mapped(self):
        self.assertIsNone(map_yy_to_four("YY", 0.9))
        self.assertIsNone(map_yy_to_four("Y", 0.9))
        self.assertIsNone(map_yy_to_four("1YY", 0.9))

    def test_cache_keeps_digits_and_adds_mapped_reads(self):
        got = cache_reads([["2", 0.5], ["1Y", 0.857], ["1H", 0.8], ["7y", 0.756]])
        self.assertEqual(got, [("2", 0.5), ("14", 0.857), ("74", 0.756)])

    def test_mapped_read_off_roster_is_dropped_before_naming_and_carry(self):
        carry_roster = {"2", "3", "4", "5", "9", "11", "13", "14", "15", "17", "19", "20", "21", "22", "23"}
        got = cache_reads([["64", 0.9], ["6Y", 0.8], ["7y", 0.756], ["1Y", 0.857], ["14", 0.7]], carry_roster)
        self.assertEqual(got, [("64", 0.9), ("14", 0.857), ("14", 0.7)])


if __name__ == "__main__":
    unittest.main()
