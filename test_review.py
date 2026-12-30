from dataclasses import replace
import json
from pathlib import Path
import unittest

from review import Signals, compare, decide, replay


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.signal = Signals("私信", "添加好友", "", "", 0, 0.80)

    def test_block_boundary_depends_on_scene(self):
        self.assertEqual(decide(self.signal)[0], "拦截")
        self.assertEqual(decide(replace(self.signal, scene="图生文"))[0], "复核")

    def test_low_confidence_alone_cannot_block(self):
        sample = replace(self.signal, text="", ocr="联 系 我", confidence=0.2)
        self.assertEqual(decide(sample)[0], "复核")
        self.assertEqual(decide(sample, False)[0], "拦截")

    def test_warning_does_not_auto_pass(self):
        sample = replace(self.signal, text="反诈提醒，请勿添加好友")
        self.assertEqual(decide(sample)[0], "复核")

    def test_unconfirmed_high_score(self):
        self.assertEqual(decide(replace(self.signal, text="早上好"))[0], "复核")

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            replace(self.signal, risk=float("nan"))

    def test_replay_denominators(self):
        cases = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
        result = compare(cases)
        self.assertEqual(result["after"], {"误拦": 0, "漏放": 0.25, "复核": 0.444})
        self.assertEqual(result["inspect"]["漏放"], ["gen-03"])
        self.assertIsNone(replay([])["rates"]["误拦"])


if __name__ == "__main__":
    unittest.main()
