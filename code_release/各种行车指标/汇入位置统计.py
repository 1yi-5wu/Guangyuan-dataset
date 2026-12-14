# -*- coding: utf-8 -*-
"""
汇入位置统计
--------------------------------
以「间隙搜索段起点 = 合流区加速车道起点」为基准，统计每辆匝道汇入车的：
  汇入位置(m) = |汇入点x − 间隙搜索段起点x|   （沿行驶方向的已用距离）
  汇入比例(%) = 汇入位置 / L × 100            （已用加速车道比例）

数据源：各数据集的分段JSON（取间隙搜索段）+ 加速度结果CSV（LaneID切换=汇入点）
输出：汇入位置统计.csv（含交通状态，从 各种行车指标_汇总.csv 匹配）
"""
import os
import re
import json
import glob
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE, '..')       # 论文后处理/
DATASET_ROOT = os.path.join(DATA_ROOT, '数据集')

# (key, csv路径, 分段JSON路径, 地点, L, ramp_lanes, target_lane)
CONFIG = [
    # ── 广园 ──
    ('DJI_0758', '广园自由流数据（服务等级AB）/加速度结果/DJI_0758_with_accel.csv',
     '广园自由流数据（服务等级AB）/DJI_0758_分段.json', '广园', 88, [5], 4),
    ('DJI_0756', '广园自由流数据（服务等级AB）/加速度结果/DJI_0756_with_accel.csv',
     '广园自由流数据（服务等级AB）/DJI_0756_分段.json', '广园', 88, [5], 4),
    ('DJI_0744', '广园拥堵数据/加速度结果/DJI_0744_with_accel.csv',
     '广园拥堵数据/DJI_0744_分段.json', '广园', 88, [5], 4),
    ('DJI_0788', '广园拥堵数据/加速度结果/DJI_0788_with_accel.csv',
     '广园拥堵数据/DJI_0788_分段.json', '广园', 88, [5], 4),
    ('DJI_0747_DE', '广园饱和流数据（服务等级DE）/0747/加速度结果/DJI_0747_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0747/DJI_0747_分段.json', '广园', 88, [5], 4),
    ('DJI_0748_DE', '广园饱和流数据（服务等级DE）/0748/加速度结果/DJI_0748_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0748/DJI_0748_分段.json', '广园', 88, [5], 4),
    ('DJI_0749_DE', '广园饱和流数据（服务等级DE）/0749/加速度结果/DJI_0749_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0749/DJI_0749_分段.json', '广园', 88, [5], 4),
    ('DJI_0783_DE', '广园饱和流数据（服务等级DE）/0783/加速度结果/DJI_0783_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0783/DJI_0783_分段.json', '广园', 88, [5], 4),
    ('DJI_0784_DE', '广园饱和流数据（服务等级DE）/0784/加速度结果/DJI_0784_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0784/DJI_0784_分段.json', '广园', 88, [5], 4),
    ('DJI_0813_DE', '广园饱和流数据（服务等级DE）/0813/加速度结果/DJI_0813_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0813/DJI_0813_分段.json', '广园', 88, [5], 4),
    # ── 龙潭 ──
    ('龙潭1435', '张凯的数据（上）/1435/加速度结果/5-龙潭立交合流区-14.35 (2)_with_accel.csv',
     '张凯的数据（上）/1435/5-龙潭立交合流区-14.35 (2)_分段.json', '龙潭', 235, [4], 3),
    ('龙潭1443', '张凯的数据（上）/1443/加速度结果/5-龙潭立交合流区-14.43_with_accel.csv',
     '张凯的数据（上）/1443/5-龙潭立交合流区-14.43_分段.json', '龙潭', 235, [4], 3),
    ('龙潭1448', '张凯的数据（上）/1448/加速度结果/5-龙潭立交合流区-14.48_with_accel.csv',
     '张凯的数据（上）/1448/5-龙潭立交合流区-14.48_分段.json', '龙潭', 235, [4], 3),
    # ── 外部数据集 ──
    ('location5', '数据集/标准数据/location5_with_accel.csv',
     '数据集/重庆大学数据集location5/5_ROI_分段.json', 'location5', 295, [8], 7),
    ('RML', '数据集/标准数据/RML_with_accel.csv',
     '数据集/东南大学/RML/blurred map_分段.json', 'RML', 220, [4], 3),
    ('YTDJ', '数据集/标准数据/YTDJ_with_accel.csv',
     '数据集/东南大学/YTDJ/blurred map_分段.json', 'YTDJ', 190, [9, 10], 8),
]


FALLBACK_SCALE = 283.0 / 3840      # 标注工具未加载标定时的默认比例尺 (m/px)
TRAJ_SCALE_FIX = {'龙潭1435': 0.07039 / 0.08765}   # 轨迹转换用错标定，按本视频标定缩放

# 场景信息文件回退表（同一合流区共用一份）
SCENE_FALLBACK = {}
for _k in ['DJI_0758', 'DJI_0756', 'DJI_0744', 'DJI_0788', 'DJI_0747_DE',
           'DJI_0748_DE', 'DJI_0749_DE', 'DJI_0783_DE', 'DJI_0784_DE', 'DJI_0813_DE']:
    SCENE_FALLBACK[_k] = '广园自由流数据（服务等级AB）/场景信息.txt'
for _k in ['龙潭1435', '龙潭1443', '龙潭1448']:
    SCENE_FALLBACK[_k] = '张凯的数据（上）/场景信息.txt'
SCENE_FALLBACK['location5'] = '数据集/重庆大学数据集location5/场景信息.txt'
SCENE_FALLBACK['RML'] = '数据集/东南大学/RML/RML-7/场景信息.txt'
SCENE_FALLBACK['YTDJ'] = '数据集/东南大学/YTDJ/YTDJ-3/场景信息.txt'


def scene_L(csv_rel, json_rel, key, field='L'):
    """从「场景信息.txt」读取加速车道长度 L（field='L'）或汇入失败段长（field='fail'）"""
    cands = []
    for rel in (json_rel, csv_rel):
        b = os.path.dirname(os.path.join(DATA_ROOT, rel))
        cands.append(os.path.join(b, '场景信息.txt'))
        cands += glob.glob(os.path.join(b, '*', '场景信息.txt'))
        cands.append(os.path.join(os.path.dirname(b), '场景信息.txt'))
    fb = SCENE_FALLBACK.get(key)
    if fb:
        cands.append(os.path.join(DATA_ROOT, fb))
    if field == 'fail':
        pat = re.compile(r'汇入失败段\s*长?度?\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)\s*m', re.I)
    else:
        pat = re.compile(r'加速车道\s*L?\s*长?度?\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)\s*m', re.I)
    for f in cands:
        try:
            with open(f, encoding='utf-8', errors='ignore') as fh:
                t = fh.read()
        except OSError:
            continue
        m = pat.search(t)
        if m:
            return float(m.group(1)), f
    return None, None



def json_scale(json_path):
    """从分段 JSON 的顶点反推它内部用的像素→米比例尺"""
    d = json.load(open(json_path, encoding='utf-8'))
    rs = []
    for s in d.get('segments', []):
        vp, vm = s.get('vertices_pix', []), s.get('vertices_m', [])
        if not vp or not vm or len(vp) != len(vm):
            continue
        for (px, _), (mx, _) in zip(vp, vm):
            if abs(px) > 1 and mx:
                rs.append(mx / px)
    return float(np.median(rs)) if rs else None


def traj_scale(csv_path):
    """轨迹自带的像素→米比例尺（轨迹没有像素列时返回 None）"""
    try:
        d = pd.read_csv(csv_path, low_memory=False,
                        usecols=['x-axis position(pix)', 'x-axis position(m)'])
    except Exception:
        return None
    xp = d['x-axis position(pix)'].values.astype(float)
    xm = d['x-axis position(m)'].values.astype(float)
    m = np.isfinite(xp) & np.isfinite(xm)
    if m.sum() < 10:
        return None
    return float(np.polyfit(xp[m], xm[m], 1)[0])


def get_seg_range(json_path, kw, conv=1.0):
    """取分段 JSON 中名称含 kw 的段的 x 范围（乘换算系数）"""
    if not os.path.exists(json_path):
        return None
    d = json.load(open(json_path, encoding='utf-8'))
    for s in d.get('segments', []):
        if kw in s.get('name', ''):
            xs = [v[0] for v in s.get('vertices_m', [])]
            if xs:
                return min(xs) * conv, max(xs) * conv
    return None


def fail_overlap_pct(json_path, conv, gap_start, L, decreasing):
    """汇入失败段与加速车道区间的重叠长度占 L 的比例（与第四章同口径）"""
    fr = get_seg_range(json_path, '汇入失败', conv)
    if fr is None or not L or L <= 0:
        return 0.0
    lane_lo, lane_hi = sorted([gap_start, gap_start - L if decreasing else gap_start + L])
    ov = max(0.0, min(fr[1], lane_hi) - max(fr[0], lane_lo))
    return ov / L * 100.0


def seg_conv_factor(json_path, csv_path, traj_fix=1.0):
    """分段 JSON 的米坐标 → 轨迹米坐标 的换算系数。

    分段边界必须落在轨迹坐标系里才可比，所以**一律换算**（与第四章同规则）。
    traj_fix：该数据集轨迹的比例尺修正（1435 用错标定），先折算到修正后的比例尺。
    """
    k_json = json_scale(json_path)
    k_traj = traj_scale(csv_path)
    if not k_json or not k_traj:
        return 1.0
    k_traj *= traj_fix
    if abs(k_json - k_traj) / k_traj <= 0.02:
        return 1.0
    return k_traj / k_json


def get_gap_start(json_path, conv=1.0):
    """从分段JSON取间隙搜索段起点（车辆先经过的那端，由调用方结合方向决定，
    这里返回 (x_min, x_max)）；conv 为 JSON 米 → 轨迹米 的换算系数"""
    if not os.path.exists(json_path):
        return None
    d = json.load(open(json_path, encoding='utf-8'))
    for s in d.get('segments', []):
        if '加速' in s.get('name', ''):   # 加速段 = 车道内第一段，靠近鼻端
            xs = [v[0] for v in s.get('vertices_m', [])]
            if xs:
                return min(xs) * conv, max(xs) * conv
    return None


def find_merge(g, ramp_lanes, target_lane):
    lanes = g['LaneID'].values
    ramp_set = set(ramp_lanes)
    for i in range(1, len(lanes)):
        if int(lanes[i-1]) in ramp_set and int(lanes[i]) == target_lane:
            return i
    return None


def main():
    # 交通状态映射（从最新汇总CSV）
    state_map = {}
    summ_path = os.path.join(BASE, '各种行车指标_汇总.csv')
    if os.path.exists(summ_path):
        summ = pd.read_csv(summ_path, encoding='utf-8-sig')
        ramp = summ[summ['角色'] == '匝道汇入车']
        for _, r in ramp.iterrows():
            state_map[(r['数据集'], int(r['车辆ID']))] = r['交通状态']

    rows = []
    for key, csv_rel, json_rel, site, L, ramp_lanes, target in CONFIG:
        csv_path = os.path.join(DATA_ROOT, csv_rel)
        json_path = os.path.join(DATA_ROOT, json_rel)
        if not os.path.exists(csv_path):
            print(f'  ⚠ {key}: CSV不存在'); continue
        L_scene, _sf = scene_L(csv_rel, json_rel, key)
        if L_scene:
            L = L_scene
        # Pm 的分母 = 可用长度 = L − 汇入失败段在车道内的长度（与第四章 4.3 同口径，
        # 汇入失败段一律按分段 JSON 标注算，不用场景信息里的实测值）
        conv = seg_conv_factor(json_path, csv_path, TRAJ_SCALE_FIX.get(key, 1.0))
        gs = get_gap_start(json_path, conv)
        if gs is None:
            print(f'  ⚠ {key}: 无间隙搜索段'); continue
        # 方向未定，两种可能各算一次重叠，取较大者——方向取反时车道区间跑到错误一侧，
        # 重叠必然接近 0，所以「取大」等价于选对了方向
        fail_len = max(fail_overlap_pct(json_path, conv, max(gs), L, True),
                       fail_overlap_pct(json_path, conv, min(gs), L, False)) / 100.0 * L
        L_usable = max(L - fail_len, 1e-6)
        if abs(conv - 1) > 1e-9:
            print(f'  [{key}] 分段JSON比例尺已换算到轨迹坐标 ×{conv:.3f}')

        df = pd.read_csv(csv_path, low_memory=False,
                         usecols=['VehicleID', 'Time(s)', 'x-axis position(m)', 'LaneID'])
        df = df.dropna(subset=['VehicleID', 'Time(s)', 'x-axis position(m)'])
        # 轨迹比例尺修正（龙潭1435 的轨迹转换用错标定，偏大 25%，须与第四章一致）
        _fix = TRAJ_SCALE_FIX.get(key)
        if _fix:
            df['x-axis position(m)'] = df['x-axis position(m)'] * _fix
            print(f'  [{key}] 轨迹比例尺修正 ×{_fix:.4f}')
        df['LaneID'] = df['LaneID'].astype(int)

        n_ok = 0
        for vid, g in df.groupby('VehicleID'):
            g = g.sort_values('Time(s)').reset_index(drop=True)
            if len(g) < 10:
                continue
            if not any(l in ramp_lanes for l in g['LaneID'].unique()):
                continue
            mi = find_merge(g, ramp_lanes, target)
            if mi is None:
                continue
            # 行驶方向
            x_arr = g['x-axis position(m)'].values
            decreasing = x_arr[0] > x_arr[-1]
            gap_start = gs[1] if decreasing else gs[0]   # 起点=先经过的端
            x_merge = float(g.iloc[mi]['x-axis position(m)'])
            used = abs(gap_start - x_merge)               # 已用距离
            pct = used / L * 100 if L > 0 else None   # 分母为整条加速车道 L（含汇入失败段）
            rows.append({
                '数据集': key, '地点': site, '车辆ID': int(vid),
                '交通状态': state_map.get((key, int(vid)), ''),
                'L(m)': L,
                '间隙段起点x(m)': round(gap_start, 1),
                '汇入点x(m)': round(x_merge, 1),
                '汇入位置(m)': round(used, 1),
                '汇入比例(%)': round(pct, 1) if pct is not None else None,
            })
            n_ok += 1
        print(f'  {key}: {n_ok} 辆')

    if not rows:
        print('无数据'); return
    out = pd.DataFrame(rows)
    out_path = os.path.join(BASE, '汇入位置统计.csv')
    out.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'\n✓ 已保存 {out_path}（{len(out)}辆）')
    print()
    print('=== 各地点 汇入位置/比例 ===')
    for site, ggg in out.groupby('地点'):
        pos = ggg['汇入位置(m)'].dropna()
        pct = ggg['汇入比例(%)'].dropna()
        print(f'{site}(n={len(ggg)}): 汇入位置 均值={pos.mean():.1f}m P50={pos.median():.1f}m | '
              f'比例 均值={pct.mean():.1f}% P50={pct.median():.1f}%')


if __name__ == '__main__':
    main()
