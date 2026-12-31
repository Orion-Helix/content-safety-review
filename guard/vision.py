"""Image I/O, perceptual search, local inference and OCR adapters."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIDE = 32
BASIS = np.cos(np.pi * np.arange(8)[:, None] * (np.arange(SIDE) + 0.5) / SIDE)


def decode(source, *, transpose=True):
    with Image.open(source) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("image exceeds the 24 MP limit")
        if transpose:
            image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def phash(image):
    pixels = np.asarray(image.convert("L").resize((SIDE, SIDE), Image.Resampling.LANCZOS))
    low = BASIS @ pixels @ BASIS.T
    low[np.abs(low) < 1e-7] = 0
    bits = (low > np.median(low)).astype(np.uint8)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


class HashIndex:
    """BK-tree in Hamming space. Preserve every ID, including equal hashes."""

    def __init__(self):
        self.root = None

    def add(self, key, name):
        if self.root is None:
            self.root = (key, [name], {})
            return
        node = self.root
        while True:
            other, names, children = node
            distance = (key ^ other).bit_count()
            if not distance:
                names.append(name)
                return
            if distance not in children:
                children[distance] = (key, [name], {})
                return
            node = children[distance]

    def find(self, key, radius=6):
        if not 0 <= radius <= 64:
            raise ValueError("invalid Hamming radius")
        pending = [self.root] if self.root else []
        matches = []
        while pending:
            other, names, children = pending.pop()
            d = (key ^ other).bit_count()
            if d <= radius:
                matches.extend((d, name) for name in names)
            pending.extend(node for k, node in children.items() if abs(k - d) <= radius)
        return sorted(matches)


def tensor(image, edge=224, normalized=False):
    rgb = np.asarray(image.resize((edge, edge), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    if normalized:
        rgb = (rgb - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    return rgb.transpose(2, 0, 1)


class Vision:
    """Run a named multi-head model, never rely on ONNX output order."""

    def __init__(self, source, heads, embedding="features", normalized=False):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.session = ort.InferenceSession(
            str(source) if isinstance(source, Path) else source,
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.heads, self.embedding, self.normalized = list(heads), embedding, normalized
        (inp,) = self.session.get_inputs()
        self.name = inp.name
        self.edge = inp.shape[-1]
        if len(set(self.heads)) != 4 or inp.shape[1:] != [3, self.edge, self.edge]:
            raise ValueError("expected NCHW and four distinct score heads")
        if not set(self.heads + [embedding]) <= {o.name for o in self.session.get_outputs()}:
            raise ValueError("missing named outputs")

    def predict(self, images):
        batch = np.stack([tensor(x, self.edge, self.normalized) for x in images])
        *scores, vec = self.session.run(self.heads + [self.embedding], {self.name: batch})
        if vec.shape != (len(images), 512) or not np.isfinite(vec).all():
            raise ValueError("invalid feature vectors")
        if any(s.shape != (len(images), 1) for s in scores):
            raise ValueError("invalid score shapes")
        probs = np.hstack(scores)
        if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
            raise ValueError("invalid probabilities")
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        vec = vec / np.maximum(norms, 1e-9)
        return [(dict(zip(self.heads, map(float, p))), v) for p, v in zip(probs, vec)]


@dataclass(frozen=True)
class Line:
    text: str
    confidence: float
    box: tuple = ()

    def __post_init__(self):
        if (
            not isinstance(self.text, str)
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("invalid OCR line")


class Reader:
    def __init__(self, mode="rapid", **kwargs):
        self.mode = mode
        if mode == "rapid":
            from rapidocr_onnxruntime import RapidOCR

            self.read = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, text_score=0.0)
        elif mode == "paddle":
            from paddleocr import PaddleOCR

            self.read = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                **kwargs,
            )
        else:
            raise ValueError("unsupported OCR engine")

    def __call__(self, image):
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        if self.mode == "rapid":
            rows, _ = self.read(bgr, use_cls=False)
            items = rows or []
        else:
            result = next(iter(self.read.predict(bgr)))
            items = zip(result["rec_polys"], result["rec_texts"], result["rec_scores"], strict=True)
        return [
            Line(text.strip(), float(conf), tuple(tuple(map(int, p)) for p in box))
            for box, text, conf in items
            if text.strip()
        ]
