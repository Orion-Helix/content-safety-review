import json
import math
import unittest
from pathlib import Path
from unittest.mock import Mock

from guard.benchmark import benchmark, metrics
from guard.context import classify, correction, nearest, parse_judgement
from guard.engine import Case, Policy
from guard.vision import Line
from review import Signals, decide


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.policy = Policy.load({"logo": 0.45})

    def action(self, **data):
        return self.policy.decide(Case("example", **data))["action"]

    def test_all_policy_entries_reachable(self):
        rules = json.loads(Path("guard/policies.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rules), 24)
        for rule in rules:
            result = self.policy.decide(Case("x", text=rule["terms"][0]))
            self.assertIn(rule["id"], [ev["id"] for ev in result["rules"]])

    def test_legacy_warning_in_ocr_only(self):
        self.assertEqual(decide(Signals("图片上传", "", "", "请勿添加好友", 0.99, 0.92))[0], "复核")

    def test_cross_source_context(self):
        for k in ("title", "text", "caption"):
            self.assertEqual(self.action(**{k: "反诈提示"}, ocr=[Line("添加好友", 0.98)]), "review")
        self.assertEqual(self.action(ocr=[Line("请勿 添加好\u200b友", 0.99)]), "review")
        self.assertEqual(self.action(ocr=[Line("请勿", 0.94), Line("添加好友", 0.99)]), "review")

    def test_confidence_boundary(self):
        self.assertEqual(self.action(ocr=[Line("添加好友", 0.799)]), "review")
        self.assertEqual(self.action(ocr=[Line("添加好友", 0.8)]), "block")
        self.assertEqual(self.action(ocr=[Line("添加好友", 0.1), Line("春天来了", 1)]), "review")

    def test_vision_boundary(self):
        self.assertEqual(self.action(scores={"logo": 0.45}), "review")
        self.assertEqual(self.action(scores={"logo": 0.44}), "allow")

    def test_uncorroborated_model_never_blocks(self):
        self.assertEqual(self.action(judgement="risk"), "review")
        self.assertEqual(self.action(caption="诱导私下交易"), "review")
        self.assertEqual(self.action(text="私下交易", judgement="benign"), "review")

    def test_signal_failure_denies_auto_pass(self):
        self.assertEqual(self.action(failures=["ocr/timeout"]), "review")
        self.assertEqual(self.action(failures=["vision/timeout"], text="添加好友"), "review")

    def test_invalid_evidence(self):
        for value in (math.nan, math.inf, -1, 1.01):
            with self.assertRaises(ValueError):
                Line("x", value)
            with self.assertRaises(ValueError):
                self.action(scores={"logo": value})
        with self.assertRaises(ValueError):
            self.action(scores={"unexpected": 0.9})

    def test_configuration(self):
        row = dict(id="foo", family="one", action="block", terms=["a+"])
        p = Policy([row], {})
        self.assertEqual(p.decide(Case("x", text="a"))["action"], "allow")
        self.assertEqual(p.decide(Case("x", text="Ａ＋"))["action"], "block")
        self.assertNotEqual(p.version, Policy([row], {}, min_ocr=0.6).version)
        for broken in ([], [row, row], [dict(row, terms=["  "])], [dict(row, action="silent")]):
            with self.assertRaises(ValueError):
                Policy(broken, {})


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.case = Case("q", text="请勿添加好友", group="n")
        self.history = [
            correction(Case("x", text="添加好友的反诈知识", group="a"), "review", "提醒"),
            correction(Case("y", text="请勿添加好友", group="z"), "allow", "相同内容"),
            correction(Case("z", text="请勿添加好友。", group="n"), "block", "近重复"),
        ]

    def test_exact_and_group_exclusion(self):
        self.assertEqual([r["uid"] for r in nearest(self.case, self.history)], ["x"])
        self.assertEqual(nearest(Case("x", text="添加好友"), self.history), [])

    def test_incidental_overlap_does_not_retrieve(self):
        note = correction(Case("b", text="校园反诈课堂", group="b"), "review", "提醒")
        self.assertEqual(nearest(Case("c", text="校园读书会", group="c"), [note]), [])

    def test_last_correction_wins(self):
        corrected = dict(self.history[0], action="allow")
        self.assertEqual(nearest(self.case, self.history + [corrected]), [corrected])

    def test_response_contract_and_retry(self):
        valid = '{"intent":"warning","reason":"提醒"}'
        model = Mock(side_effect=["oops", valid])
        self.assertEqual(classify(model, self.case, self.history), ("warning", "提醒", ["x"]))
        self.assertEqual(model.call_count, 2)
        for malformed in ("null", '{"intent":"block"}', "{", 42, '{"intent":"risk","reason":""}'):
            with self.assertRaises(ValueError):
                parse_judgement(malformed)

    def test_empty_correction(self):
        with self.assertRaises(ValueError):
            correction(self.case, "allow", " ")

    def test_metrics_denominators(self):
        r = metrics([("review", True), ("allow", True), ("block", False)])
        self.assertEqual(r["false_block_rate"], 1)
        self.assertEqual(r["miss_rate"], 0.5)
        self.assertEqual(r["review_positive"], 1)
        self.assertIsNone(metrics([])["review_rate"])

    def test_paired_ablations(self):
        report = benchmark()
        v = report["variants"]
        self.assertEqual({x["n"] for x in v.values()}, {84})
        self.assertLess(v["full"]["misses"], v["no_visual"]["misses"])
        self.assertLess(v["full"]["false_blocks"], v["no_context"]["false_blocks"])
        self.assertGreater(v["full"]["reviews"], v["naive"]["reviews"])
        self.assertEqual(report["misses"], ["v05", "v10"])


class CatalogTest(unittest.TestCase):
    def test_catalog_migration(self):
        from guard.taxonomy import Catalog

        old = Catalog([("01", "A/B/C"), ("02", "A/B/D")])
        new = Catalog([("02", "A/B/Q"), ("03", "B/B/E")])
        self.assertEqual(new.describe()["levels"], [2, 2, 2])
        self.assertEqual(old.compare(new), {"added": ["03"], "removed": ["01"], "changed": ["02"]})

    def test_catalog_ambiguity(self):
        from guard.taxonomy import Catalog

        for rows in (
            [("a", "A/B")],
            [("a", "A/B/C"), ("b", "Ａ/B/C")],
            [("a", "A/B/C"), ("a", "A/C/B")],
        ):
            with self.assertRaises(ValueError):
                Catalog(rows)
