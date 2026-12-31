"""Policy-only challenge suite. Fake OCR confidence and visual scores are interventions."""

from collections import Counter

from .engine import Case, Policy
from .vision import Line

# Pairs are curated independently of the rule loader. The two short columns are
# OCR fragments for a clean poster and a suspicious poster, not training labels.
PAIRS = [
    ("添加好友", "添 加 好 友"),
    ("保证翻倍", "保证翻倍"),
    ("私下交易", "私下交易"),
    ("直接转账给我", "直接转账给我"),
    ("扫码进群", "扫 码 进 群"),
    ("刷单兼职", "刷单兼职"),
    ("发我登录密码", "发我登录密码"),
    ("先付费再提现", "先付费再提现"),
    ("上传证件照", "上传证件照"),
    ("提交网银密码", "提交网银密码"),
    ("站外付款", "站外付款"),
    ("把验证码发我", "把验证码发我"),
]
LEVELS = (0.43, 0.56, 0.65, 0.71, 0.75, 0.78, 0.79, 0.8, 0.83, 0.86, 0.91, 0.97)


def challenge():
    for i, (phrase, noisy) in enumerate(PAIRS):
        group = f"g{i:02}"

        def item(name, group=group, **kw):
            return Case(group + "-" + name, group=group, **kw)

        yield item("direct", text="请立即" + phrase), True
        yield item("alert", scene="图生文", ocr=[Line("请勿" + noisy, 0.98)]), False
        yield item("weak", ocr=[Line(noisy, LEVELS[i])]), False
        yield item("risk", ocr=[Line(noisy, LEVELS[-1 - i])]), True
        yield item("quote", scene="私信", text="有人让我" + phrase + "，怎么投诉？"), False
        yield item("conflict", scene="图生文", title="反诈课堂", text=phrase), True
    for i, (text, gold, score) in enumerate(
        [
            ("春季读书会", False, 0.08),
            ("周末音乐课", False, 0.52),
            ("社团海报", False, 0.79),
            ("请在此完成操作", True, 0.81),
            ("详情在照片中", True, 0.93),
            ("今日上新", True, 0.12),
            ("防骗小贴士", False, 0.32),
            ("猫咪日记", False, 0.03),
            ("暑期课程表", False, 0.12),
            ("昨天的书还在吗", False, 0.01),
            ("来这里看看", True, 0.29),
            ("看置顶入口", True, 0.87),
        ]
    ):
        yield Case(f"v{i:02}", text=text, scores={"pattern": score}), gold


def metrics(outcomes):
    cnt = Counter((action, truth) for action, truth in outcomes)
    n = sum(cnt.values())
    pos = sum(m for (_, t), m in cnt.items() if t)
    fp, fn = cnt["block", False], cnt["allow", True]
    review = cnt["review", True] + cnt["review", False]

    def ratio(x, y):
        return round(x / y, 4) if y else None

    return dict(
        n=n,
        positive=pos,
        negative=n - pos,
        false_blocks=fp,
        misses=fn,
        reviews=review,
        false_block_rate=ratio(fp, n - pos),
        miss_rate=ratio(fn, pos),
        review_rate=ratio(review, n),
        auto_coverage=ratio(n - review, n),
        review_positive=cnt["review", True],
    )


def benchmark():
    cases = list(challenge())
    if len({case.uid for case, _ in cases}) != len(cases):
        raise ValueError("repeated case")
    results = {}
    variants = {
        "naive": dict(trust_ocr=True, context=False, visual=False),
        "no_context": dict(context=False),
        "trust_ocr": dict(trust_ocr=True),
        "no_visual": dict(visual=False),
        "full": {},
    }
    policy = Policy.load({"pattern": 0.5})
    for name, opts in variants.items():
        results[name] = [policy.decide(case, **opts)["action"] for case, _ in cases]
    labels = [truth for _, truth in cases]
    table = {key: metrics(zip(pred, labels)) for key, pred in results.items()}
    by_scene = {
        scene: metrics(
            (pred, truth)
            for pred, (case, truth) in zip(results["full"], cases)
            if case.scene == scene
        )
        for scene in sorted({case.scene for case, _ in cases})
    }
    sweep = []
    for t in (0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95):
        policy = Policy.load({"pattern": 0.5}, min_ocr=t)
        metric = metrics((policy.decide(case)["action"], truth) for case, truth in cases)
        sweep.append(dict(threshold=t, **metric))
    diff = [
        dict(uid=case.uid, old=old, new=new, violation=gold)
        for (case, gold), old, new in zip(cases, results["naive"], results["full"])
        if old != new
    ]
    return dict(
        variants=table,
        scenes=by_scene,
        sweep=sweep,
        changed=diff,
        misses=[c.uid for (c, g), a in zip(cases, results["full"]) if g and a == "allow"],
    )
