# -*- coding: utf-8 -*-
"""把兰海（自由流）和广园拥堵（DJI_0744）的分段图旋转 180° 后重导。

只旋转航拍底图与区段多边形；图下方信息带由标注工具重新生成，文字保持正立。
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from PyQt5.QtWidgets import QApplication  # noqa: E402
from PIL import Image  # noqa: E402

app = QApplication([])

import importlib  # noqa: E402
mod = importlib.import_module('分段标注_Pro')

TARGETS = [
    dict(json='数据集/重庆大学数据集location5/5_ROI_分段.json',
         dest='拼图/自由流/5_ROI_分段.png',
         inline=True),
    dict(json='广园拥堵数据/DJI_0744_分段.json',
         dest='拼图/拥堵流/DJI_0744_分段.png',
         inline=False),
]


def resolve_image(jp, d):
    p = d.get('image_path') or ''
    if p and os.path.exists(p):
        return p
    alt = os.path.join(os.path.dirname(jp), d.get('image', ''))
    return alt if os.path.exists(alt) else None


def flip_pts(pts, W, H):
    return [[W - 1 - float(x), H - 1 - float(y)] for x, y in pts]


def main():
    tmp = tempfile.mkdtemp(prefix='_rot180_', dir=BASE)
    for t in TARGETS:
        jp = os.path.join(BASE, t['json'])
        d = json.load(open(jp, encoding='utf-8'))
        img_path = resolve_image(jp, d)
        if not img_path:
            raise SystemExit('缺底图: ' + t['json'])
        img = Image.open(img_path).convert('RGB')
        W, H = img.size
        rot = img.transpose(Image.ROTATE_180)

        rot_img = os.path.join(tmp, 'rot.png')
        rot_json = os.path.join(tmp, 'rot_分段.json')
        rot.save(rot_img)

        d['image'] = 'rot.png'
        d['image_path'] = rot_img
        d['image_width'], d['image_height'] = W, H
        d['calibration_file'] = ''
        rt, rb = d.get('road_top_y_norm'), d.get('road_bottom_y_norm')
        if rt is not None and rb is not None:
            d['road_top_y_norm'] = 1 - rb
            d['road_bottom_y_norm'] = 1 - rt

        for s in d.get('segments', []):
            if 'vertices_pix' in s:
                s['vertices_pix'] = flip_pts(s['vertices_pix'], W, H)
        for cs in d.get('cross_sections', []):
            for k in ('p1_pix', 'p2_pix'):
                if k in cs:
                    cs[k] = flip_pts([cs[k]], W, H)[0]
        for ms in d.get('measurements', []):
            for k in ('p1', 'p2'):
                if k in ms:
                    ms[k] = flip_pts([ms[k]], W, H)[0]
        for dr in d.get('display_regions', []):
            if 'vertices_pix' in dr:
                dr['vertices_pix'] = flip_pts(dr['vertices_pix'], W, H)

        with open(rot_json, 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False, indent=2)

        win = mod.build_window(rot_img, ask_load=False)
        win.chk_show_cross.setChecked(False)
        win.chk_show_measure.setChecked(False)
        win.label_inline = t['inline']
        win.out_path = rot_json
        win._export_png()
        mod._WINDOWS.clear()
        win.close()
        del win

        dest = os.path.join(BASE, t['dest'])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        out_png = os.path.splitext(rot_json)[0] + '.png'
        shutil.copy2(out_png, dest)
        print('✓', t['dest'], Image.open(dest).size)

    shutil.rmtree(tmp, ignore_errors=True)
    print('旋转重导完成')


if __name__ == '__main__':
    main()
