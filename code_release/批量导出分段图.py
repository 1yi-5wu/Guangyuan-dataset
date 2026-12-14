# -*- coding: utf-8 -*-
"""批量导出分段标注图（方案B 版式），导出时关闭「显示断面」「显示距离」。

对 `第四章/第四章指标计算.py` 的 CONFIG 里用到的每个数据集，读取其 *_分段.json，
按其中的 image_path（或 JSON 同名图片）建窗口，取消两个显示开关后调用 _export_png()。
输出覆盖各自目录下的同名 PNG；旧 PNG 备份到 备份_分段图_重导/（保持相对路径）。
"""
import ast
import importlib
import json
import os
import re
import shutil
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from PyQt5.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
mod = importlib.import_module('分段标注_Pro')

BACKUP = os.path.join(BASE, '备份_分段图_重导')


def config_seg_jsons():
    src = open(os.path.join(BASE, '第四章', '第四章指标计算.py'), encoding='utf-8').read()
    m = re.search(r'CONFIG = \[(.*?)\n\]', src, re.S)
    cfg = ast.literal_eval('[' + m.group(1) + ']')
    seen, out = set(), []
    for item in cfg:
        seg = item[2]
        if seg and seg not in seen:
            seen.add(seg)
            out.append(seg)
    return out


def resolve_image(seg_json_path):
    d = json.load(open(seg_json_path, encoding='utf-8'))
    p = d.get('image_path') or ''
    if p and os.path.exists(p):
        return p
    alt = os.path.join(os.path.dirname(seg_json_path), d.get('image', ''))
    return alt if os.path.exists(alt) else None


def main():
    os.makedirs(BACKUP, exist_ok=True)
    segs = config_seg_jsons()
    print(f'共 {len(segs)} 个分段 JSON')
    ok = skip = fail = 0
    for rel in segs:
        jp = os.path.join(BASE, rel)
        png = os.path.splitext(jp)[0] + '.png'
        if not os.path.exists(jp):
            print('  缺 JSON:', rel)
            skip += 1
            continue
        img = resolve_image(jp)
        if not img:
            print('  缺底图:', rel)
            skip += 1
            continue
        try:
            # 备份旧 PNG
            if os.path.exists(png):
                bak_dir = os.path.join(BACKUP, os.path.dirname(rel))
                os.makedirs(bak_dir, exist_ok=True)
                bak = os.path.join(bak_dir, os.path.basename(png))
                if not os.path.exists(bak):
                    shutil.copy2(png, bak)
            win = mod.build_window(img, ask_load=True)
            win.chk_show_cross.setChecked(False)
            win.chk_show_measure.setChecked(False)
            win.out_path = jp
            win._export_png()
            mod._WINDOWS.clear()
            win.close()
            del win
            ok += 1
        except Exception as e:
            print(f'  ✗ {rel}: {e}')
            fail += 1
    print(f'\n完成：成功 {ok}，跳过 {skip}，失败 {fail}')
    print('旧图备份:', BACKUP)


if __name__ == '__main__':
    main()
