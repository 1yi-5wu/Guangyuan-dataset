# -*- coding: utf-8 -*-
"""重导「自由流_分段对比 / 拥堵流_分段对比」用到的六张分段图。

版式改动（2026-11-03）：
  - 底部信息带字号按固定像素（LABEL_BOOST=1.8）；拼图 target_w=1800 时标签约 36 px；
  - 龙潭、兰海高速、RML、YTDJ 标签直接居中到区段（label_inline=True），不画黑色指示线；
    同一侧差一点点放不下时，标签左右微调（整组松弛）留在本行，实在放不下才下移一行；
    广园（自由流/拥堵流）仍用短指示线；
  - 区段交界处加纵向灰色虚线，从色条向上接到航拍里该区段的顶边。
导出时关闭「显示断面」「显示距离」，与拼图原素材一致。
"""
import os
import shutil
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from PyQt5.QtWidgets import QApplication  # noqa: E402

app = QApplication([])

import importlib  # noqa: E402
import json  # noqa: E402

mod = importlib.import_module('分段标注_Pro')

# (JSON 相对路径, 拼图目标相对路径, 标签是否直接居中到区段)
ITEMS = [
    ('广园自由流数据（服务等级AB）/DJI_0756_分段.json',
     '拼图/自由流/DJI_0756_分段.png', False),
    ('张凯的数据（上）/1443/5-龙潭立交合流区-14.43_分段.json',
     '拼图/自由流/5-龙潭立交合流区-14.43_分段.png', True),
    ('数据集/重庆大学数据集location5/5_ROI_分段.json',
     '拼图/自由流/5_ROI_分段.png', True),
    ('广园拥堵数据/DJI_0744_分段.json',
     '拼图/拥堵流/DJI_0744_分段.png', False),
    ('数据集/东南大学/RML/blurred map_分段.json',
     '拼图/拥堵流/RML.png', True),
    ('数据集/东南大学/YTDJ/blurred map_分段.json',
     '拼图/拥堵流/YTDJ.png', True),
]

BACKUP = os.path.join(BASE, '备份_拼图_五号_20261103', '原始PNG')


def resolve_image(jp):
    d = json.load(open(jp, encoding='utf-8'))
    p = d.get('image_path') or ''
    if p and os.path.exists(p):
        return p
    alt = os.path.join(os.path.dirname(jp), d.get('image', ''))
    return alt if os.path.exists(alt) else None


def main():
    os.makedirs(BACKUP, exist_ok=True)
    ok = fail = 0
    for rel_json, rel_png, inline in ITEMS:
        jp = os.path.join(BASE, rel_json)
        if not os.path.exists(jp):
            print('缺 JSON:', rel_json)
            fail += 1
            continue
        img = resolve_image(jp)
        if not img:
            print('缺底图:', rel_json)
            fail += 1
            continue
        src_png = os.path.splitext(jp)[0] + '.png'
        dst_png = os.path.join(BASE, rel_png)
        # 备份原始 PNG（同名文件会覆盖）
        if os.path.exists(src_png):
            tag = os.path.basename(os.path.dirname(jp)) + '_' + os.path.basename(src_png)
            shutil.copy2(src_png, os.path.join(BACKUP, tag))
        try:
            win = mod.build_window(img, ask_load=False)
            win.chk_show_cross.setChecked(False)
            win.chk_show_measure.setChecked(False)
            win.label_inline = inline
            win.out_path = jp
            win._export_png()
            mod._WINDOWS.clear()
            win.close()
            del win
            shutil.copy2(src_png, dst_png)
            from PIL import Image
            print(f'✓ {rel_json} → {rel_png}  {Image.open(dst_png).size}')
            ok += 1
        except Exception as e:
            print(f'✗ {rel_json}: {e}')
            fail += 1
    print(f'\n完成：成功 {ok}，失败 {fail}')
    print('原始 PNG 备份:', BACKUP)


if __name__ == '__main__':
    main()
