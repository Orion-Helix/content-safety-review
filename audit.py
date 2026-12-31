"""Entry point for the offline audit lab."""

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

from guard.benchmark import benchmark
from guard.context import LocalChat, LocalMLX, correction
from guard.engine import Case, Policy
from guard.lab import load_model, train
from guard.pipeline import Pipeline
from guard.taxonomy import Catalog
from guard.vision import Line, Reader, decode


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def report(directory, traces, summary, thresholds):
    payload = dict(rows=traces, bench=summary, thresholds=thresholds)
    html = Path(__file__).with_name("guard").joinpath("report.html").read_text(encoding="utf-8")
    data = encode(payload).replace("<", r"\u003c").replace(">", r"\u003e")
    (directory / "report.html").write_text(html.replace("/*DATA*/null", data), encoding="utf-8")


def images(opt):
    if opt.command == "demo":
        from guard.examples import demo

        yield from demo()
    else:
        for i, source in enumerate(opt.paths):
            uid = f"scan-{i + 1:03}"
            try:
                image = decode(source)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                yield None, dict(uid=uid)
                continue
            yield (
                image,
                dict(uid=uid, scene=opt.scene, title=opt.title, text=opt.text, group=opt.group),
            )


def read_lines(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def feedback(opt):
    rows = read_lines(opt.out / "trace.jsonl")
    (row,) = [r for r in rows if r["uid"] == opt.uid]
    case = Case(
        row["uid"],
        row["scene"],
        row["title"],
        row["text"],
        row["caption"],
        [Line(**ln) for ln in row["ocr"]],
        group=row["group"],
    )
    data = correction(case, opt.action, opt.reason)
    with opt.feedback.open("a", encoding="utf-8") as f:
        f.write(encode(data) + "\n")
    print("人工复核记录已保存", opt.feedback)


def scan(opt, summary):
    model_dir = opt.model_dir or opt.out
    if not (model_dir / "visual.onnx").exists():
        if opt.model_dir:
            raise FileNotFoundError("model not found; run train first")
        train(model_dir)
    vision, limits = load_model(model_dir)
    policy = Policy.load(limits, opt.policy, min_ocr=opt.confidence)
    semantic = None
    if opt.port:
        semantic = LocalChat(opt.port, opt.model)
    elif opt.mlx:
        semantic = LocalMLX(opt.mlx)
    history = read_lines(opt.feedback) if opt.feedback else []
    pipe = Pipeline(vision, policy, Reader(opt.ocr), semantic, history)
    results = []
    for image, kw in images(opt):
        if image is None:
            trace = policy.decide(Case(kw["uid"], failures=["decode/error"]))
            trace.update(ocr=[], near=[], title="", caption="", text="", group="", examples=[])
        else:
            trace = pipe.analyze(image, **kw)
            image.thumbnail((720, 540))
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=86)
            trace["preview"] = base64.b64encode(buf.getvalue()).decode()
            trace["size"] = list(image.size)
        trace.update(engine=opt.ocr, semantic=type(semantic).__name__ if semantic else "off")
        print(trace["uid"], trace["action"], trace["reason"], *trace["failures"])
        results.append(trace)
    with (opt.out / "trace.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(encode({k: v for k, v in r.items() if k != "preview"}) + "\n")
    report(opt.out, results, summary, limits)
    print(opt.out / "report.html")
    if any(r["failures"] for r in results):
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description="离线图文审核与复核实验室")
    sub = parser.add_subparsers(required=True, dest="command")
    for mode in ("catalog", "train", "benchmark", "scan", "demo", "correct"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--out", type=Path, default=Path("runs"))
        if mode == "catalog":
            cmd.add_argument(
                "--policy", type=Path, default=Path(__file__).with_name("guard") / "policies.json"
            )
            cmd.add_argument("--previous", type=Path)
        if mode == "correct":
            cmd.add_argument("uid")
            cmd.add_argument("action", choices=["block", "review", "allow"])
            cmd.add_argument("reason")
            cmd.add_argument("--feedback", type=Path, required=True)
        if mode == "scan":
            cmd.add_argument("paths", nargs="+", type=Path)
            cmd.add_argument("--scene", choices=["图片上传", "图生文", "私信"], default="图片上传")
            for flag in ("title", "text", "group"):
                cmd.add_argument("--" + flag, default="")
        if mode in ("scan", "demo"):
            cmd.add_argument("--model-dir", type=Path)
            cmd.add_argument("--ocr", choices=["rapid", "paddle"], default="rapid")
            cmd.add_argument("--policy", type=Path)
            cmd.add_argument("--confidence", type=float, default=0.8)
            services = cmd.add_mutually_exclusive_group()
            services.add_argument("--port", type=int)
            services.add_argument("--mlx", type=Path)
            cmd.add_argument("--model", default="local")
            cmd.add_argument("--feedback", type=Path)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    if opt.command == "catalog":

        def catalog(src):
            return Catalog.from_rules(json.loads(src.read_text(encoding="utf-8")))

        current = catalog(opt.policy)
        data = current.describe()
        if opt.previous:
            data["diff"] = catalog(opt.previous).compare(current)
        print(encode(data))
    elif opt.command == "train":
        print(encode(train(opt.out)))
    elif opt.command == "correct":
        feedback(opt)
    else:
        result = benchmark()
        (opt.out / "benchmark.json").write_text(encode(result), encoding="utf-8")
        if opt.command == "benchmark":
            print(json.dumps(result["variants"], indent=2))
        else:
            scan(opt, result)


if __name__ == "__main__":
    main()
