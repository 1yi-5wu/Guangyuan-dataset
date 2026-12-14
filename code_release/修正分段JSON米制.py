# -*- coding: utf-8 -*-
"""修正广园 10 个「分段 JSON」里被放大的米制坐标。

问题：标注工具未加载标定时退回 fallback 0.073698 m/px（=283/3840），
而广园各视频的真实比例尺是 0.0580~0.0607 m/px（由轨迹 CSV 的 x_pix→x_m 拟合），
所以 JSON 里的 vertices_m / x_min_m / x_max_m / x_span_m / length_m 被放大约 21~27%。

做法：对每个 JSON，按其对应视频的比例尺把 x 米制坐标乘 factor = k_traj / k_json，
重算 x_min_m / x_max_m / x_span_m / length_m；测量与断面的 x 米值同步换算。
原始文件备份到 备份_米制修正/。
"""
import json
import os
import shutil

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [
    ('广园自由流数据（服务等级AB）/DJI_0756_分段.json',
     '广园自由流数据（服务等级AB）/加速度结果/DJI_0756_with_accel.csv'),
    ('广园自由流数据（服务等级AB）/DJI_0758_分段.json',
     '广园自由流数据（服务等级AB）/加速度结果/DJI_0758_with_accel.csv'),
    ('广园拥堵数据/DJI_0744_分段.json',
     '广园拥堵数据/加速度结果/DJI_0744_with_accel.csv'),
    ('广园拥堵数据/DJI_0788_分段.json',
     '广园拥堵数据/加速度结果/DJI_0788_with_accel.csv'),
    ('广园饱和流数据（服务等级DE）/0747/DJI_0747_分段.json',
     '广园饱和流数据（服务等级DE）/0747/加速度结果/DJI_0747_with_accel.csv'),
    ('广园饱和流数据（服务等级DE）/0748/DJI_0748_分段.json',
     '广园饱和流数据（服务等级DE）/0748/加速度结果/DJI_0748_with_accel.csv'),
    ('广园饱和流数据（服务等级DE）/0749/DJI_0749_分段.json',
     '广园饱和流数据（服务等级DE）/0749/加速度结果/DJI_0749_with_accel.csv'),
    ('广园饱和流数据（服务等级DE）/0783/DJI_0783_分段.json',
     '广园饱和流数据（服务等级DE）/0783/加速度结果/DJI_0783_with_accel.csv'),
    ('广园饱和流数据（服务等级DE）/0784/DJI_0784_分段.json',
     '广园饱和流数据（服务等级DE）/0784/加速度结果/DJI_0784_with_accel.csv'),
    ('广园饱和流数据（服务等级DE）/0813/DJI_0813_分段.json',
     '广园饱和流数据（服务等级DE）/0813/加速度结果/DJI_0813_with_accel.csv'),
]
BACKUP = os.path.join(BASE, '备份_米制修正')


def k_json(seg):
    rs = []
    for s in seg.get('segments', []):
        vp = np.array(s.get('vertices_pix', []), float)
        vm = np.array(s.get('vertices_m', []), float)
        if vp.ndim != 2 or vp.shape != vm.shape or not len(vp):
            continue
        mask = np.abs(vp[:, 0]) > 1
        rs += list(vm[mask, 0] / vp[mask, 0])
    rs = [r for r in rs if np.isfinite(r) and r > 0]
    return float(np.median(rs)) if rs else None


def k_traj(csv_path):
    d = pd.read_csv(csv_path, usecols=['x-axis position(pix)', 'x-axis position(m)']).dropna()
    return float(np.polyfit(d['x-axis position(pix)'], d['x-axis position(m)'], 1)[0])


def seg_length_m(verts):
    """与 分段标注_Pro.compute_segment_length_m 一致"""
    n = len(verts)
    edges = [np.hypot(verts[(i + 1) % n][0] - verts[i][0],
                      verts[(i + 1) % n][1] - verts[i][1]) for i in range(n)]
    half = n // 2
    if half < 2:
        return max(edges)
    return max((edges[i] + edges[(i + half) % n]) / 2 for i in range(half))


def main():
    os.makedirs(BACKUP, exist_ok=True)
    for seg_rel, csv_rel in PAIRS:
        jp = os.path.join(BASE, seg_rel)
        cp = os.path.join(BASE, csv_rel)
        if not (os.path.exists(jp) and os.path.exists(cp)):
            print('跳过（文件缺失）:', seg_rel)
            continue
        seg = json.load(open(jp, encoding='utf-8'))
        kj = k_json(seg)
        kt = k_traj(cp)
        factor = kt / kj
        if abs(factor - 1) < 0.02:
            print(f'✓ 已一致，跳过: {seg_rel}（比值 {factor:.4f}）')
            continue

        # 备份
        bak_dir = os.path.join(BACKUP, os.path.dirname(seg_rel))
        os.makedirs(bak_dir, exist_ok=True)
        bak = os.path.join(bak_dir, os.path.basename(seg_rel))
        if not os.path.exists(bak):
            shutil.copy2(jp, bak)

        # 分段：x 米制 × factor，重算长度与范围
        for s in seg.get('segments', []):
            vm = np.array(s['vertices_m'], float)
            vm[:, 0] *= factor
            s['vertices_m'] = [[round(float(a), 2), round(float(b), 2)] for a, b in vm]
            xs = vm[:, 0]
            s['x_min_m'] = round(float(xs.min()), 2)
            s['x_max_m'] = round(float(xs.max()), 2)
            s['x_span_m'] = round(float(xs.max() - xs.min()), 2)
            s['length_m'] = round(float(seg_length_m(vm)), 2)

        # 测量：主要沿行车方向（|dx|>|dy|）才按 x 比例缩放
        for ms in seg.get('measurements', []):
            p1, p2 = ms.get('p1'), ms.get('p2')
            if p1 and p2 and abs(p2[0] - p1[0]) >= abs(p2[1] - p1[1]):
                ms['dist_m'] = round(float(ms['dist_m']) * factor, 2)

        # 断面：x_m / p1_m / p2_m 的 x 分量
        for cs in seg.get('cross_sections', []):
            if 'x_m' in cs:
                cs['x_m'] = round(float(cs['x_m']) * factor, 2)
            for k in ('p1_m', 'p2_m'):
                if isinstance(cs.get(k), list) and len(cs[k]) == 2:
                    cs[k][0] = round(float(cs[k][0]) * factor, 2)

        # 显示区域：有米制顶点则同步
        for kr in seg.get('display_regions', []) or []:
            vm = kr.get('vertices_m') or []
            for v in vm:
                if isinstance(v, list) and len(v) == 2:
                    v[0] = round(float(v[0]) * factor, 2)

        with open(jp, 'w', encoding='utf-8') as f:
            json.dump(seg, f, ensure_ascii=False, indent=2)
        print(f'✓ 修正 {seg_rel}: k_json {kj:.5f} → k_traj {kt:.5f}（×{factor:.4f}），'
              f'加速段→失败段 {seg["segments"][1]["x_max_m"] - seg["segments"][-1]["x_min_m"]:.1f} m')

    print('\n备份目录:', BACKUP)


if __name__ == '__main__':
    main()
