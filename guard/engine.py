"""Deterministic, provenance-aware routing. No labels are accepted by Case."""

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .taxonomy import Catalog
from .vision import Line


def clean(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\s\u200b-\u200f\ufeff]+", "", text)


@dataclass
class Case:
    uid: str
    scene: str = "图片上传"
    title: str = ""
    text: str = ""
    caption: str = ""
    ocr: list[Line] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    judgement: str = "unknown"
    group: str = ""

    def __post_init__(self):
        if not self.uid or self.scene not in {"图片上传", "图生文", "私信"}:
            raise ValueError("invalid case or scene")
        if self.judgement not in {"unknown", "risk", "warning", "benign", "uncertain"}:
            raise ValueError("invalid judgement")
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in self.scores.values()):
            raise ValueError("invalid score")


class Policy:
    @classmethod
    def load(cls, limits, file=None, **opts):
        src = Path(file) if file else Path(__file__).with_name("policies.json")
        records = json.loads(src.read_text(encoding="utf-8"))
        Catalog.from_rules(records)
        return cls.from_records(records, limits, **opts)

    @classmethod
    def from_records(cls, records, limits, **opts):
        return cls(records, limits, **opts)

    def __init__(self, records, limits, min_ocr=0.8):
        if not 0 <= min_ocr <= 1 or any(not 0 <= v <= 1 for v in limits.values()):
            raise ValueError("thresholds must be in [0,1]")
        ids = set()
        self.rules = []
        for row in records:
            key, action = row["id"], row["action"]
            if not key or key in ids or action not in {"allow", "review", "block"}:
                raise ValueError("invalid rule action or duplicate id")
            if not isinstance(row["terms"], list) or not row["terms"] or not row["family"]:
                raise ValueError("rules need a family and a non-empty term list")
            terms = [clean(x) for x in row["terms"]]
            if not all(terms):
                raise ValueError("empty term")
            ids.add(key)
            # A disjunction of escaped literals, longest first.
            pattern = re.compile("|".join(map(re.escape, sorted(terms, key=len, reverse=True))))
            self.rules.append((key, row["family"], action, pattern))
        if not self.rules:
            raise ValueError("empty rule set")
        self.limits, self.min_ocr = dict(limits), min_ocr
        cfg = json.dumps([records, limits, min_ocr], sort_keys=True).encode()
        self.version = hashlib.sha256(cfg).hexdigest()[:12]

    def decide(self, case, *, context=True, trust_ocr=False, visual=True):
        if case.scores and set(case.scores) != set(self.limits):
            raise ValueError("score heads must match the threshold configuration")
        fields = [
            ("title", case.title, 1.0),
            ("text", case.text, 1.0),
            ("caption", case.caption, 1.0),
        ]
        fields.extend((f"ocr:{i}", line.text, line.confidence) for i, line in enumerate(case.ocr))
        evidence, warnings, strong, uncertain = [], [], [], []
        for source, content, prob in fields:
            text = clean(content)
            for key, family, level, regex in self.rules:
                match = regex.search(text)
                if not match:
                    continue
                item = dict(
                    id=key,
                    family=family,
                    source=source,
                    match=match.group(),
                    confidence=prob,
                    level=level,
                )
                evidence.append(item)
                if level == "allow":
                    warnings.append(key)
                elif (
                    level == "review"
                    or source == "caption"
                    or (prob < self.min_ocr and not trust_ocr)
                ):
                    uncertain.append(key)
                else:
                    strong.append(key)
        activated = sorted(k for k, v in case.scores.items() if visual and v >= self.limits[k])
        signal = bool(strong or uncertain or activated or case.judgement in {"risk", "uncertain"})
        # "allow" is context evidence. It can never veto a risk and force a pass.
        if case.failures:
            action, reason = "review", "依赖异常，转人工"
        elif signal and context and (warnings or case.judgement == "warning"):
            action, reason = "review", "提醒或转述与风险证据并存"
        elif strong and case.judgement in {"benign", "uncertain"}:
            action, reason = "review", "语义判断与规则不一致"
        elif strong:
            action, reason = "block", "直接风险证据达到拦截条件"
        elif uncertain:
            action, reason = "review", "弱证据、低置信 OCR 或仅有图像描述"
        elif activated:
            action, reason = "review", "仅有视觉线索，需核实"
        elif signal:
            action, reason = "review", "语义模型提出风险或不确定"
        else:
            action, reason = "allow", "未发现风险线索"
        return dict(
            uid=case.uid,
            scene=case.scene,
            action=action,
            reason=reason,
            rules=evidence,
            visual=activated,
            scores=case.scores,
            policy=self.version,
            judgement=case.judgement,
            failures=case.failures,
        )
