"""Reproducible, self-trained visual cues. These are not violation labels."""

import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw

from .vision import Vision, tensor

HEADS = ("matrix", "card", "seal", "stripes")
EDGE = 128


def draw_sample(seed):
    r = Random(seed)
    bg = r.randint(211, 255)
    image = Image.new("RGB", (EDGE, EDGE), (bg, bg, bg))
    pen = ImageDraw.Draw(image)
    for _ in range(r.randint(1, 8)):
        x, y = r.randrange(110), r.randrange(126)
        pen.rectangle((x, y, x + r.randrange(9, 50), y + r.randrange(1, 4)), fill=(145,) * 3)
    labels = [int(r.random() < 0.32) for _ in HEADS]
    # Each primitive may occupy any quadrant, independently of its class.
    for kind, loc in enumerate(r.sample(range(4), 4)):
        x, y = 64 * (loc % 2) + r.randint(2, 14), 64 * (loc // 2) + r.randint(2, 14)
        color = (r.randint(10, 90),) * 3
        width = r.randint(39, 48)
        if not labels[kind]:
            if r.random() < 0.38:
                pen.line((x, y, x + width, y + width // 2), fill=color, width=2)
        elif kind == 0:
            for row in range(10):
                for col in range(10):
                    if r.random() < 0.58:
                        a, b = x + 4 * col, y + 4 * row
                        pen.rectangle((a, b, a + 3, b + 3), fill=color)
        elif kind == 1:
            pen.rectangle((x, y, x + width, y + 30), outline=color, width=3)
            pen.rectangle((x + 4, y + 5, x + 16, y + 22), fill=color)
            for d in (7, 14, 21):
                pen.line((x + 20, y + d, x + width - 4, y + d), fill=color, width=2)
        elif kind == 2:
            pen.ellipse((x, y, x + width, y + width), outline=color, width=3)
            pen.ellipse((x + 6, y + 6, x + width - 6, y + width - 6), outline=color, width=2)
        else:
            for d in range(0, width, 9):
                pen.line((x + d, y, x + d, y + width), fill=color, width=4)
    return image, labels


def raw_features(pixels):
    # Shared descriptor: pooled first and second central moments on a 16 x 16 grid.
    z = 1 - pixels.mean(axis=1)
    blocks = z.reshape(-1, 16, 8, 16, 8)
    avg = blocks.mean(axis=(2, 4))
    var = (blocks**2).mean(axis=(2, 4)) - avg**2
    return np.concatenate([avg.reshape(-1, 256), var.reshape(-1, 256)], 1)


def data(start, n):
    images, labels = zip(*(draw_sample(i) for i in range(start, start + n)))
    batches = [
        raw_features(np.stack([tensor(pic, EDGE) for pic in images[j : j + 32]]))
        for j in range(0, n, 32)
    ]
    return np.vstack(batches), np.array(labels), images


def fit(x, y):
    # L2-regularized binary cross-entropy, four independent sigmoid heads.
    mean, scale = x.mean(0), x.std(0).clip(0.02)
    z = (x - mean) / scale
    w, b = np.zeros((512, 4)), np.zeros(4)
    for _ in range(240):
        delta = (sigmoid(z @ w + b) - y) / len(y)
        w -= 0.16 * (z.T @ delta + 0.012 * w)
        b -= 0.16 * delta.sum(0)
    w /= scale[:, None]
    return w, b - mean @ w


def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-60, 60)))


def export(w, b):
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper

    node = h.make_node

    def value(name, shape):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

    def const(name, x):
        return numpy_helper.from_array(np.asarray(x, dtype=np.float32), name)

    pool = dict(kernel_shape=[8, 8], strides=[8, 8])
    nodes = [
        node("ReduceMean", ["pixels"], ["gray"], axes=[1], keepdims=1),
        node("Sub", ["one", "gray"], ["x"]),
        node("Mul", ["x", "x"], ["sq"]),
        node("AveragePool", ["x"], ["mean"], **pool),
        node("AveragePool", ["sq"], ["moment"], **pool),
        node("Mul", ["mean", "mean"], ["m2"]),
        node("Sub", ["moment", "m2"], ["variance"]),
        node("Concat", ["mean", "variance"], ["maps"], axis=1),
        node("Flatten", ["maps"], ["features"], axis=1),
        node("Gemm", ["features", "W", "b"], ["logits"]),
        node("Sigmoid", ["logits"], ["prob"]),
        node("Split", ["prob"], list(HEADS), axis=1),
    ]
    graph = h.make_graph(
        nodes,
        "Poster cues",
        [value("pixels", [None, 3, EDGE, EDGE])],
        [value(k, [None, 1]) for k in HEADS] + [value("features", [None, 512])],
        [const("W", w), const("b", b), const("one", 1)],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 15)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def stats(y, p, t):
    hit = p >= t
    tp, fp, fn = int(sum(hit & (y == 1))), int(sum(hit & (y == 0))), int(sum(~hit & (y == 1)))
    return dict(tp=tp, fp=fp, fn=fn, f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4))


def train(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    x, y, _ = data(0, 1536)
    w, b = fit(x, y)
    dev, labels, _ = data(10000, 384)
    probs = sigmoid(dev @ w + b)
    limits = {}
    for j, name in enumerate(HEADS):

        def score(t, j=j):
            return stats(labels[:, j], probs[:, j], t)["f1"], t

        limits[name] = max([i / 100 for i in range(10, 96)], key=score)
    blob = export(w, b)
    runner = Vision(blob, HEADS)
    test, gold, images = data(20000, 512)
    observed = np.array([list(p.values()) for p, _ in runner.predict(images)])
    error = float(abs(observed - sigmoid(test @ w + b)).max())
    if error > 1e-4:
        raise RuntimeError(f"NumPy / ONNX mismatch {error}")
    report = dict(
        sha256=hashlib.sha256(blob).hexdigest(),
        limits=limits,
        train=1536,
        dev=384,
        test=512,
        max_abs_error=error,
        metrics={
            name: stats(gold[:, j], observed[:, j], limits[name]) for j, name in enumerate(HEADS)
        },
    )
    (folder / "visual.onnx").write_bytes(blob)
    (folder / "visual.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_model(folder):
    path = Path(folder)
    meta = json.loads((path / "visual.json").read_text(encoding="utf-8"))
    blob = (path / "visual.onnx").read_bytes()
    if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
        raise ValueError("model and thresholds do not match")
    return Vision(blob, HEADS), meta["limits"]
