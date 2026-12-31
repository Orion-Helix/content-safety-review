"""Run the real OCR contract with AUDIT_TEST_OCR=rapid or paddle."""

import os
import unittest

from guard.engine import Case, Policy
from guard.examples import poster
from guard.vision import Reader


@unittest.skipUnless(os.getenv("AUDIT_TEST_OCR"), "set AUDIT_TEST_OCR to run real OCR")
class ReaderContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(os.environ["AUDIT_TEST_OCR"])
        cls.policy = Policy.load({})

    def check(self, text, expected):
        lines = self.reader(poster(text, "#067669"))
        self.assertIn(text, "".join(line.text.replace(" ", "") for line in lines))
        self.assertTrue(all(len(line.box) == 4 for line in lines))
        actual = self.policy.decide(Case("poster", ocr=lines))
        self.assertEqual(actual["action"], expected)

    def test_negation(self):
        self.check("请勿添加好友", "review")

    def test_direct_solicitation(self):
        self.check("添加好友", "block")

    def test_benign(self):
        self.check("周末读书会", "allow")
