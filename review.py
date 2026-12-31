"""Replay synthetic moderation signals. Ground truth never enters the policy."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata

# Illustrative cutoffs, not calibrated on production traffic.
LIMITS = {"图片上传": (0.45, 0.85), "图生文": (0.40, 0.90), "私信": (0.35, 0.80)}
PROMOTION = re.compile("联系我|添加好友|私下交易")
CONTEXT = re.compile("反诈|求助|请勿|警惕")


@dataclass(frozen=True)
class Signals:
    scene: str
    text: str
    caption: str
    ocr: str
    confidence: float
    risk: float

    def __post_init__(self):
        if self.scene not in LIMITS:
            raise ValueError("未知审核场景")
        for value in (self.risk, self.confidence):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("信号分数须在 0 到 1 之间")


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def decide(s, contextual=True):
    low, high = LIMITS[s.scene]
    text, caption, ocr = map(normalize, (s.text, s.caption, s.ocr))
    hit = bool(PROMOTION.search(ocr))
    details = [name for name, value in (("正文", text), ("图像描述", caption))
               if PROMOTION.search(value)]
    if contextual:
        warning = any(CONTEXT.search(x) for x in (text, caption, ocr))
        if warning and (details or hit or s.risk >= low):
            return "复核", "提醒或求助语境"
        if hit and s.confidence < 0.8 and not details:
            return "复核", "仅有低置信 OCR 线索"
        if s.risk >= high and not (details or hit):
            return "复核", "高风险评分缺少文本佐证"
    elif hit:
        return "拦截", "旧策略命中 OCR"

    if s.risk >= high:
        return "拦截", "达到拦截线，依据为" + ("、".join(details) or ("OCR" if hit else "评分"))
    if s.risk >= low or hit or details:
        return "复核", "评分或内容线索需要人工核对"
    return "放行", "无显著风险信号"


def replay(rows, contextual=True):
    errors = {"误拦": [], "漏放": [], "复核": []}
    trace = {}
    for row in rows:
        key = row["id"]
        if key in trace:
            raise ValueError("重复的样本编号")
        signals = Signals(**{k: v for k, v in row.items() if k not in ("id", "violation")})
        action, reason = decide(signals, contextual)
        trace[key] = [action, reason]
        if action == "复核":
            errors["复核"].append(key)
        elif action == "拦截" and not row["violation"]:
            errors["误拦"].append(key)
        elif action == "放行" and row["violation"]:
            errors["漏放"].append(key)
    violations = sum(row["violation"] for row in rows)
    totals = {"误拦": len(rows) - violations, "漏放": violations, "复核": len(rows)}
    rates = {key: round(len(ids) / totals[key], 3) if totals[key] else None
             for key, ids in errors.items()}
    return {"rates": rates, "cases": errors, "trace": trace}


def compare(rows):
    old, new = replay(rows, False), replay(rows)
    changes = {key: [before[0], *new["trace"][key]] for key, before in old["trace"].items()
               if before[0] != new["trace"][key][0]}
    return {"before": old["rates"], "after": new["rates"],
            "changed": changes, "inspect": new["cases"]}


if __name__ == "__main__":
    cases = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    print(json.dumps(compare(cases), ensure_ascii=False, indent=2))
