# -*- coding: utf-8 -*-
"""张凯式竖排拼图（图片在左、右侧一列地点标签，Times New Roman）。

三组输出：
  合流区拼图.png      —— 五个地点的航拍条带（统一裁成 1012×104）
  自由流_分段对比.png —— 自由流三个地点的分段图（含自带信息带，按宽度缩放）
  拥堵流_分段对比.png —— 拥堵流三个地点

版式：MARGIN=14、GAP=10、每条图片 1 px 浅灰描边。
五地点拼图默认 TARGET_W=1240，右侧标签 30 px 一行（地点名, 长度）；
两张分段对比图用 target_w=1800 等比例放大实景图，右侧标签 40 px 两行
（地点名 / 长度，长度行缩进到地名开头，无逗号）。
用法：cd 拼图 && python 拼合_合流区.py
"""
import os
import re

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

TARGET_W = 1240
MARGIN = 14
GAP = 10
LABEL_GAP = 14
STRIP_H = 104                  # cover 模式下的图片高度（5 地点那张）

LABEL_FONT = 'C:/Windows/Fonts/times.ttf'
LABEL_FALLBACK = 'C:/Windows/Fonts/msyh.ttc'
LABEL_SIZE = 40
LABEL_COLOR = (20, 20, 20)
BORDER_COLOR = (210, 210, 210)

# ① 五地点航拍条带（cover 裁切，bias 控制保留左/右）
ITEMS_SITES = [
    ('广园.png', '(a) Guangyuan, 88m', 0.50),
    ('龙潭.png', '(b) Longtan, 235m', 0.50),
    ('兰海.png', '(c) Lanhai Expwy, 295m', 0.35),
    ('YTDJ.png', '(d) YTDJ, 190m', 0.50),
    ('RML.png', '(e) RML, 220m', 0.50),
]

# ② 两个交通状态的分段图（按宽度缩放，保留图内信息带）
ITEMS_FREE = [
    ('自由流/DJI_0756_分段.png', '(a) Guangyuan\n88m'),
    ('自由流/5_ROI_分段.png', '(b) Lanhai Expwy\n295m'),
    ('自由流/5-龙潭立交合流区-14.43_分段.png', '(c) Longtan\n235m'),
]
ITEMS_CONG = [
    ('拥堵流/DJI_0744_分段.png', '(a) Guangyuan\n88m'),
    ('拥堵流/RML.png', '(b) RML\n220m'),
    ('拥堵流/YTDJ.png', '(c) YTDJ\n190m'),
]


def load_font(size):
    for fp in (LABEL_FONT, LABEL_FALLBACK):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def cover_crop(im, w, h, bias=0.5):
    """等比缩放到填满 w×h，再按 bias 位置裁剪（bias=0 保左，1 保右）"""
    s = max(w / im.width, h / im.height)
    im2 = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))),
                    Image.LANCZOS)
    left = round((im2.width - w) * min(max(bias, 0.0), 1.0))
    top = round((im2.height - h) * 0.5)
    return im2.crop((left, top, left + w, top + h))


def fit_width(im, w):
    return im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)


def build(out_name, items, mode='cover', label_w=None, target_w=TARGET_W,
          label_size=LABEL_SIZE):
    font = load_font(label_size)
    probe = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    # 标签列宽按最长一行自动定；两个状态拼图固定同一列宽，保证图内字号一致
    auto_w = max(
        max(probe.textbbox((0, 0), line, font=font)[2] for line in lab.split('\n'))
        for _, lab, *_ in items) + 16
    label_w = max(auto_w, label_w) if label_w else auto_w
    img_w = target_w - 2 * MARGIN - LABEL_GAP - label_w

    rows = []
    for item in items:
        fn, lab = item[0], item[1]
        im = Image.open(os.path.join(HERE, fn)).convert('RGB')
        if mode == 'cover':
            im = cover_crop(im, img_w, STRIP_H, item[2] if len(item) > 2 else 0.5)
        else:
            im = fit_width(im, img_w)
        rows.append((lab, im))
        print(f'  [{out_name}] {lab}: {fn} → {im.size}')

    total_h = MARGIN * 2 + sum(im.height for _, im in rows) + GAP * (len(rows) - 1)
    canvas = Image.new('RGB', (target_w, total_h), (255, 255, 255))
    d = ImageDraw.Draw(canvas)

    y = MARGIN
    for lab, im in rows:
        canvas.paste(im, (MARGIN, y))
        d.rectangle([MARGIN, y, MARGIN + im.width - 1, y + im.height - 1],
                    outline=BORDER_COLOR, width=1)
        lines = lab.split('\n')
        bbs = [d.textbbox((0, 0), line, font=font) for line in lines]
        hs = [bb[3] - bb[1] for bb in bbs]
        line_gap = max(2, int(label_size * 0.12))
        total_h = sum(hs) + line_gap * (len(lines) - 1)
        yy = y + (im.height - total_h) / 2
        # 第二行（长度）缩进到地点名开头，不再从 (a) 编号下面开始
        prefix_w = 0
        if len(lines) > 1:
            m = re.match(r'^(\([a-zA-Z]\)\s*)', lines[0])
            if m:
                prefix_w = d.textbbox((0, 0), m.group(1), font=font)[2]
        for i, (line, bb, th) in enumerate(zip(lines, bbs, hs)):
            x_text = MARGIN + im.width + LABEL_GAP + (prefix_w if i > 0 else 0)
            d.text((x_text, yy - bb[1]), line, font=font, fill=LABEL_COLOR)
            yy += th + line_gap
        y += im.height + GAP

    out = os.path.join(HERE, out_name)
    canvas.save(out)
    print(f'✓ {out_name}: {canvas.width}x{canvas.height} px')


def main():
    # 总合流区拼图保持原来的一行标签；两张状态拼图用 40 px 两行标签
    build('合流区拼图.png', ITEMS_SITES, mode='cover', label_size=30)
    build('自由流_分段对比.png', ITEMS_FREE, mode='fit', label_w=315,
          target_w=1800, label_size=40)
    build('拥堵流_分段对比.png', ITEMS_CONG, mode='fit', label_w=315,
          target_w=1800, label_size=40)


if __name__ == '__main__':
    main()
