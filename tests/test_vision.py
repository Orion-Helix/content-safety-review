import io
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from PIL import Image

from audit import report
from guard.benchmark import benchmark
from guard.engine import Policy
from guard.lab import draw_sample, load_model, train
from guard.pipeline import Pipeline
from guard.vision import HashIndex, Line, decode, phash


class ImageTest(unittest.TestCase):
    def test_index_matches_exhaustive_search(self):
        rng = random.Random(7)
        keys = [rng.getrandbits(64) for _ in range(180)] + [0, 0, 1, 2, 3]
        index = HashIndex()
        for i, key in enumerate(keys):
            index.add(key, i)
        for radius in (0, 2, 6, 12, 64):
            for key in keys[::13] + [0]:
                expected = sorted(
                    ((x ^ key).bit_count(), i)
                    for i, x in enumerate(keys)
                    if (x ^ key).bit_count() <= radius
                )
                self.assertEqual(index.find(key, radius), expected)

    def test_reencoding(self):
        im, _ = draw_sample(80)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        self.assertLessEqual((phash(im) ^ phash(decode(buf))).bit_count(), 6)

    def test_bad_file(self):
        with self.assertRaises(OSError):
            decode(io.BytesIO(b"no image"))

    def test_report_escapes_user_content(self):
        with TemporaryDirectory() as tmp:
            report(Path(tmp), [{"text": "</script><script>alert(1)</script>"}], benchmark(), {})
            output = (Path(tmp) / "report.html").read_text(encoding="utf-8")
            self.assertNotIn("<script>alert(1)", output)
            self.assertNotIn("/*DATA*/null", output)


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.stats = train(cls.folder.name)
        cls.model, cls.limits = load_model(cls.folder.name)
        cls.policy = Policy.load(cls.limits)
        cls.im = Image.new("RGB", (256, 256), "white")

    def test_export_parity(self):
        self.assertLess(self.stats["max_abs_error"], 1e-4)
        self.assertEqual(
            (self.stats["train"], self.stats["dev"], self.stats["test"]), (1536, 384, 512)
        )
        self.assertTrue(all(x["f1"] > 0.65 for x in self.stats["metrics"].values()))

    def test_batch_consistency(self):
        images = [draw_sample(i)[0] for i in range(5)]
        batch = self.model.predict(images)
        for img, (p, vec) in zip(images, batch, strict=True):
            self.assertEqual(len(vec), 512)
            self.assertEqual(len(p), 4)
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1, places=5)
            single = self.model.predict([img])[0][0]
            np.testing.assert_allclose(list(p.values()), list(single.values()), atol=1e-5)

    def test_mixed_versions_rejected(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "visual.json").write_text(json.dumps(self.stats))
            (Path(tmp) / "visual.onnx").write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_model(tmp)

    def test_same_image_different_intent(self):
        pipe = Pipeline(self.model, self.policy, lambda im: [Line("私下交易", 0.98)])
        a = pipe.analyze(self.im, uid="a")
        b = pipe.analyze(self.im, uid="b", text="求助，对方要求私下交易")
        self.assertEqual((a["action"], b["action"]), ("block", "review"))
        self.assertEqual(b["near"][0]["hamming"], 0)
        with self.assertRaises(ValueError):
            pipe.analyze(self.im, uid="b")

    def test_ocr_timeout(self):
        reader = Mock(side_effect=TimeoutError)
        result = Pipeline(self.model, self.policy, reader).analyze(self.im, uid="x")
        self.assertEqual(result["action"], "review")
        self.assertIn("ocr/TimeoutError", result["failures"])

    def test_vision_failure(self):
        model = Mock()
        model.predict.side_effect = RuntimeError
        r = Pipeline(model, self.policy, lambda im: []).analyze(self.im, uid="x")
        self.assertEqual(r["action"], "review")
        self.assertIn("vision/RuntimeError", r["failures"])

    def test_two_step_model(self):
        mock = Mock(side_effect=["风险警示牌", '{"intent":"warning","reason":"转述"}'])
        r = Pipeline(self.model, self.policy, lambda im: [], mock).analyze(
            self.im, uid="x", text="私下交易"
        )
        self.assertEqual(r["action"], "review")
        self.assertEqual(mock.call_count, 2)
        self.assertIn("风险警示牌", mock.call_args.args[0])
        self.assertIsNone(mock.call_args.args[1])

    def test_malformed_model(self):
        model = Mock(side_effect=["普通海报", "bad", "bad"])
        r = Pipeline(self.model, self.policy, lambda im: [], model).analyze(self.im, uid="x")
        self.assertEqual(r["action"], "review")
        self.assertIn("judgement/JSONDecodeError", r["failures"])
