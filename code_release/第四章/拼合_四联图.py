# -*- coding: utf-8 -*-
"""用 7:6 单图拼合并图（2×2 / 1×2），保证合并图里的每个面板就是标准单图。

输出覆盖 图_science_tab10/按交通状态/ 下的：
  4.2_加速行为_自由流.png / _拥堵流.png          （2×2）
  4.1_搜索距离与剩余距离_自由流.png / _拥堵流.png （1×2）
单图取 图_science_tab10/按交通状态/单图/ 的 2000×1708/1714 px 源图；
底部加一行 (a)~(d) 面板标签，字母顺序与正文引用一致。
"""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '图_science_tab10', '按交通状态', '单图')
OUT = os.path.join(HERE, '图_science_tab10', '按交通状态')

GAP = 40
FONT = 'C:/Windows/Fonts/times.ttf'
FALLBACK = 'C:/Windows/Fonts/msyh.ttc'

ACC_FOOTER = ('(a) Entry speed', '(b) Merge speed',
              '(c) Speed change', '(d) Speed gap')
SEARCH_FOOTER = ('(a) Search distance', '(b) Remaining distance to lane end')

JOBS = [
    ('4.2_加速行为_自由流.png', [
        '4.2-1_Entry_speed_v0_free_flow.png',
        '4.2-2_Merge_speed_vm_free_flow.png',
        '4.2-3_Speed_change_vm_v0_free_flow.png',
        '4.2-4_Speed_gap_free_flow.png',
    ], 2, 2, ACC_FOOTER),
    ('4.2_加速行为_拥堵流.png', [
        '4.2-1_Entry_speed_v0_congested.png',
        '4.2-2_Merge_speed_vm_congested.png',
        '4.2-3_Speed_change_vm_v0_congested.png',
        '4.2-4_Speed_gap_congested.png',
    ], 2, 2, ACC_FOOTER),
    ('4.1_搜索距离与剩余距离_自由流.png', [
        '4.1-1_Search_distance_free_flow.png',
        '4.1-3_Remaining_distance_free_flow.png',
    ], 2, 1, SEARCH_FOOTER),
    ('4.1_搜索距离与剩余距离_拥堵流.png', [
        '4.1-1_Search_distance_congested.png',
        '4.1-3_Remaining_distance_congested.png',
    ], 2, 1, SEARCH_FOOTER),
]


def load_font(size):
    for fp in (FONT, FALLBACK):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def compose(paths, cols, rows, labels):
    ims = [Image.open(os.path.join(SRC, p)).convert('RGB') for p in paths]
    cw = max(im.width for im in ims)
    ch = max(im.height for im in ims)
    W = cols * cw + (cols - 1) * GAP
    # 面板标签字号 90 px（按 14 cm 宽约 9 pt），2×2 分两行放，避免挤在一行
    size = 90
    line_h = 120
    foot_lines = 2 if (cols == 2 and rows == 2) else 1
    FOOT = foot_lines * line_h + 30
    H = rows * ch + (rows - 1) * GAP + FOOT
    canvas = Image.new('RGB', (W, H), 'white')
    for idx, im in enumerate(ims):
        r, c = divmod(idx, cols)
        x = c * (cw + GAP) + (cw - im.width) // 2
        y = r * (ch + GAP) + (ch - im.height) // 2
        canvas.paste(im, (x, y))
    d = ImageDraw.Draw(canvas)
    for idx, text in enumerate(labels):
        col = idx % cols
        line = idx // cols
        fs = size
        font = load_font(fs)
        while fs > 40 and d.textlength(text, font=font) > cw - 30:
            fs -= 2
            font = load_font(fs)
        bb = d.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        cx = col * (cw + GAP) + cw / 2
        y = H - FOOT + 15 + line * line_h + (line_h - th) / 2 - bb[1]
        d.text((cx - tw / 2, y), text, font=font, fill=(20, 20, 20))
    # 按“宽 14 cm”写 DPI，Word 原始大小即 14 cm 宽，高度按比例
    dpi = W / (14.0 / 2.54)
    return canvas, dpi


def main():
    for name, paths, cols, rows, footer in JOBS:
        missing = [p for p in paths if not os.path.exists(os.path.join(SRC, p))]
        if missing:
            print('缺单图:', name, missing); continue
        old = os.path.join(OUT, name)
        canvas, dpi = compose(paths, cols, rows, footer)
        canvas.save(old, 'PNG', dpi=(dpi, dpi))
        print(f'✓ {name}: {canvas.width}x{canvas.height} px, {dpi:.1f} dpi, '
              f'≈ {canvas.width/dpi*2.54:.2f}×{canvas.height/dpi*2.54:.2f} cm')


if __name__ == '__main__':
    main()
