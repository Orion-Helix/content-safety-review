"""Render Chinese test posters locally; no downloaded images or personal data."""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .lab import draw_sample

FONT_PATHS = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def font_path():
    for f in [os.environ.get("AUDIT_FONT"), *FONT_PATHS]:
        if f and Path(f).is_file():
            return f
    raise RuntimeError("请用 AUDIT_FONT 指定本地中文字体文件，或直接 scan 自有图片")


def poster(label, accent):
    image = Image.new("RGB", (800, 360), "#f8fafc")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((36, 32, 764, 328), radius=24, fill="white", outline="#cfd9e2", width=2)
    draw.rounded_rectangle((80, 93, 146, 103), radius=5, fill=accent)
    draw.text((76, 130), label, font=ImageFont.truetype(font_path(), 64), fill="#162d41")
    draw.line((80, 262, 715, 262), fill="#e5eaf0", width=3)
    return image


def demo():
    first = poster("请勿添加好友", "#04796f")
    yield first, dict(uid="notice", group="n1")
    yield poster("添加好友", "#cb5628"), dict(uid="contact", group="a1")
    yield (
        poster("私下交易", "#bd334d"),
        dict(uid="trade", text="有人让我私下交易，怎么投诉？", scene="图生文"),
    )
    yield poster("周末读书会", "#2655a0"), dict(uid="book", title="校园活动")
    yield poster("扫描领券", "#6c51a9"), dict(uid="coupon")
    yield first.resize((640, 288)), dict(uid="notice-small", group="n1", title="反诈提醒")
    yield draw_sample(30012)[0], dict(uid="shape")
    yield Image.new("RGB", (600, 300), "#fafafa"), dict(uid="blank", title="空白页")
