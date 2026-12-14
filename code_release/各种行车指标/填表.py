# -*- coding: utf-8 -*-
"""
自动填写行车指标表格（修正版）
--------------------------------
对每辆指定的匝道汇入车，自动计算所有指标并填入 Excel 表格。

修正点：
  ① v0 = 加速段起始处的速度（非鼻端断面）
  ② 主线均速 = 匝道车进入初始操纵段时，主线车道1+2的平均速度
  ③ 前后车 = 匝道车汇入后同车道（lane_target）的车（已正确）
  ④ TCI = (Dacc_need + Dsearch_need + Dmerge_need) / L
     v_target: 0744/0749取主线均速，0758/龙潭取主线均速-10
     a = 2 m/s²
     L = 交互弹窗输入
"""
import os
import re
import sys
import json
import glob
import numpy as np
import pandas as pd
from openpyxl import load_workbook
import tkinter as tk
from tkinter import simpledialog

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE, '..')
TABLE_PATH = os.path.join(BASE, '表格.xlsx')
OUT_PATH = os.path.join(BASE, '表格_已填写.xlsx')

# TCI 参数
TCI_TSEARCH = 2.0     # 间隙搜索时间 s（与论文正文「取值为 2s」一致，2026-10-08 由 1.5 改为 2.0）
TCI_TMERGE = 2.0      # 汇流操纵时间 s

# 平均加速度算法（对加速段起点→汇入点的逐帧加速度聚合）
#   'net' : abs(mean(a))   净平均（加减速会抵消，原版）
#   'abs' : mean(abs(a))   绝对值均值（加减速都计入强度，推荐）
#   'rms' : sqrt(mean(a²)) 均方根（对大加速度更敏感）
A_MEASURE_MODE = 'abs'

# ── 配置 ──
# ramp_vids 为空时：自动查找该数据集所有成功汇入的匝道车
# traffic 字段：启用自动判据(AUTO_STATE_ENABLE)的数据集会被主线均速覆盖
CONFIG = {
    'DJI_0758': {
        'folder': '广园自由流数据（服务等级AB）',
        'traffic': '自由流',
        'ramp_vids': [],   # 自动查找
        'file_prefix': 'DJI_0758',
    },
    'DJI_0756': {
        'folder': '广园自由流数据（服务等级AB）',
        'traffic': '自由流',
        'ramp_vids': [],   # 自动查找（分段JSON复用0758）
        'file_prefix': 'DJI_0756',
    },
    'DJI_0749': {
        'folder': '广园饱和流数据（服务等级CD）',
        'traffic': '饱和流',
        'ramp_vids': [],   # 自动查找（混合状态，按主线均速判）
    },
    'DJI_0744': {
        'folder': '广园拥堵数据',
        'traffic': '拥堵流',
        'ramp_vids': [],   # 自动查找
        'file_prefix': 'DJI_0744',
    },
    'DJI_0788': {
        'folder': '广园拥堵数据',
        'traffic': '拥堵流',
        'ramp_vids': [],   # 自动查找（分段JSON复用0744）
        'file_prefix': 'DJI_0788',
    },
    # 新增：饱和流DE（每个视频独立 key，避免和 CD 的 0749 冲突）
    'DJI_0747_DE': {'folder': '广园饱和流数据（服务等级DE）/0747', 'traffic': '饱和流', 'ramp_vids': []},
    'DJI_0748_DE': {'folder': '广园饱和流数据（服务等级DE）/0748', 'traffic': '饱和流', 'ramp_vids': []},
    'DJI_0749_DE': {'folder': '广园饱和流数据（服务等级DE）/0749', 'traffic': '饱和流', 'ramp_vids': []},
    'DJI_0783_DE': {'folder': '广园饱和流数据（服务等级DE）/0783', 'traffic': '饱和流', 'ramp_vids': []},
    'DJI_0784_DE': {'folder': '广园饱和流数据（服务等级DE）/0784', 'traffic': '饱和流', 'ramp_vids': []},
    'DJI_0813_DE': {'folder': '广园饱和流数据（服务等级DE）/0813', 'traffic': '饱和流', 'ramp_vids': []},
    '5-龙潭立交合流区-14.35 (2)': {
        'folder': '张凯的数据（上）/1435',
        'traffic': '自由流',
        'ramp_vids': [],   # 自动查找
    },
    '5-龙潭立交合流区-14.43': {
        'folder': '张凯的数据（上）/1443',
        'traffic': '自由流',
        'ramp_vids': [],   # 自动查找
    },
    '5-龙潭立交合流区-14.48': {
        'folder': '张凯的数据（上）/1448',
        'traffic': '自由流',
        'ramp_vids': [],   # 自动查找
    },
    # ═══ 外部数据集（重庆大学 location5 / 东南大学 RML、YTDJ）═══
    # minx 语义由 场景信息.txt 确定；L=加速车道长（官方）
    'location5': {
        'std_csv': '../数据集/标准数据/location5_标准.csv',
        'seg_json': '../数据集/重庆大学数据集location5/5_ROI_分段.json',
        'site': 'location5',
        'ramp_lanes': [8], 'target_lane': 7, 'mainline_lanes': [5, 6, 7],
        'L': 295.0, 'traffic': '自由流', 'ramp_vids': [],
    },
    'RML': {
        'std_csv': '../数据集/标准数据/RML_标准.csv',
        'seg_json': '../数据集/东南大学/RML/blurred map_分段.json',
        'site': 'RML',
        'ramp_lanes': [4], 'target_lane': 3, 'mainline_lanes': [1, 2, 3],
        'L': 220.0, 'traffic': '拥堵流', 'ramp_vids': [],
    },
    'YTDJ': {
        'std_csv': '../数据集/标准数据/YTDJ_标准.csv',
        'seg_json': '../数据集/东南大学/YTDJ/blurred map_分段.json',
        'site': 'YTDJ',
        'ramp_lanes': [9, 10], 'target_lane': 8, 'mainline_lanes': [6, 7, 8],
        'L': 190.0, 'traffic': '拥堵流', 'ramp_vids': [],
    },
}

# v_target 规则：按地点取该地点主线速度的 P85（85%位速度）作为目标速度
#   广园/龙潭 用自由流数据的 P85；location5/RML/YTDJ 用主线全部数据
#   （RML/YTDJ 只有拥堵流数据，没有自由流可取）。
#   注意：不再写死常量——常量会随数据修正而过期（例：龙潭曾写 67.0，那是
#   「1435 未修正 + 只用 1435/1448 两段」时代的 P85；修正后应为 60.4）。
#   SITE_V_TARGET 在下面 traj_scale_fix 定义之后由 compute_v_targets() 现算。
V_TARGET_SRC = {
    # 广园拥堵流（2026-10-19 确认）：v_target 用拥堵工况视频（0744/0788）主线 P85，
    # 与天生只有拥堵流数据的 RML/YTDJ 口径一致；自由流仍用 0756/0758 的 P85。
    '广园':      {'lanes': [1, 2, 3, 4], 'keys': ['DJI_0756', 'DJI_0758'],
                  'by_state': {'拥堵流': ['DJI_0744', 'DJI_0788']}},
    '龙潭':      {'lanes': [1, 2, 3],    'keys': ['5-龙潭立交合流区-14.35 (2)',
                                                 '5-龙潭立交合流区-14.43',
                                                 '5-龙潭立交合流区-14.48']},
    'location5': {'lanes': [5, 6, 7],    'keys': ['location5']},
    'RML':       {'lanes': [1, 2, 3],    'keys': ['RML']},
    'YTDJ':      {'lanes': [6, 7, 8],    'keys': ['YTDJ']},
}

def get_site(key):
    """根据数据集 key 判断地点（外部数据集用显式 site）"""
    cfg = CONFIG.get(key, {})
    if 'site' in cfg:
        return cfg['site']
    return '龙潭' if '龙潭' in key else '广园'

# ── 交通状态自动判据（仅广园数据集使用，龙潭固定为自由流）──
# 根据主线均速（km/h）分档：
AUTO_STATE_ENABLE = ['DJI_0758', 'DJI_0756', 'DJI_0749', 'DJI_0744', 'DJI_0788',
                     'DJI_0747_DE', 'DJI_0748_DE', 'DJI_0749_DE',
                     'DJI_0783_DE', 'DJI_0784_DE', 'DJI_0813_DE',
                     'location5', 'RML', 'YTDJ']
AUTO_STATE_THRESH = {
    '拥堵流': (0, 23),     # 主线均速 < 23
    '饱和流': (23, 50),    # 23 ≤ 主线均速 < 50
    '自由流': (50, 999),   # 主线均速 ≥ 50
}


# 轨迹比例尺修正：轨迹转换用错标定的数据集（按「本视频标定 / 轨迹实际比例尺」）
#   龙潭1435：轨迹用 0.08765 m/px，本视频标定 0.07039。佐证：主线车道宽 52px →
#   用标定 3.66m（正常）、用轨迹比例尺 4.56m（过宽）。1443/1448 无需修正。
TRAJ_SCALE_FIX = {
    '龙潭1435': 0.07039 / 0.08765,
}


def traj_scale_fix(key, cfg=None):
    """取该数据集的轨迹比例尺修正系数。

    CONFIG 里龙潭用的还是旧数据集名（5-龙潭立交合流区-14.xx），本表按新名
    （龙潭1435）登记，直接按 key 查会取不到、修正被静默跳过。键名查不到时，
    用视频编号（如 1435）在键与文件夹名里兜底匹配。
    """
    if key in TRAJ_SCALE_FIX:
        return TRAJ_SCALE_FIX[key]
    hay = ' '.join([str(key), str((cfg or {}).get('folder', '')),
                    str((cfg or {}).get('file_prefix', ''))])
    for k, v in TRAJ_SCALE_FIX.items():
        num = re.search(r'\d{3,4}', k)
        if num and num.group(0) in hay:
            return v
    return None

FALLBACK_SCALE = 283.0 / 3840      # 标注工具未加载标定时的默认比例尺 (m/px)


def _v_target_csv(key):
    """取该数据集用于现算 v_target 的轨迹 CSV（与 load_data 的解析方式一致）"""
    cfg = CONFIG.get(key, {})
    if cfg.get('std_csv'):
        p = os.path.join(BASE, cfg['std_csv'])       # 与 load_data 一致：相对脚本目录
        return p if os.path.exists(p) else None
    folder = cfg.get('folder')
    if not folder:
        return None
    pat = f"{cfg.get('file_prefix') or '*'}*_with_accel.csv"
    hits = sorted(glob.glob(os.path.join(DATA_ROOT, folder, '**', pat), recursive=True))
    return hits[0] if hits else None


def _p85_mainline(keys, lanes):
    """若干数据集 CSV 的主线车道逐帧速度 P85（含轨迹比例尺修正）"""
    vals = []
    for key in keys:
        p = _v_target_csv(key)
        if not p:
            continue
        df = pd.read_csv(p, usecols=['LaneID', 'speed_smooth(km/h)'], low_memory=False)
        fix = traj_scale_fix(key, CONFIG.get(key))
        if fix:
            df['speed_smooth(km/h)'] = df['speed_smooth(km/h)'] * fix
        s = df.loc[df['LaneID'].isin(lanes), 'speed_smooth(km/h)'].dropna()
        s = s[(s > 0) & (s <= 130.0)]
        if len(s):
            vals.append(s.values)
    return round(float(np.percentile(np.concatenate(vals), 85)), 1) if vals else None


def compute_v_targets():
    """现算各地点的 v_target = 该地点主线车道逐帧速度的 P85（含轨迹比例尺修正）

    自由流数据不可得的地点（RML/YTDJ 只拍到拥堵流）用其全部主线数据。
    """
    return {site: _p85_mainline(spec['keys'], spec['lanes'])
            for site, spec in V_TARGET_SRC.items()}


def compute_v_targets_by_state():
    """(地点, 交通状态) → v_target 覆盖表（V_TARGET_SRC 里写了 by_state 的才有）"""
    out = {}
    for site, spec in V_TARGET_SRC.items():
        for state, keys in (spec.get('by_state') or {}).items():
            out[(site, state)] = _p85_mainline(keys, spec['lanes'])
    return out


SITE_V_TARGET = compute_v_targets()
SITE_STATE_V_TARGET = compute_v_targets_by_state()


def vt_of(site, state=None):
    """取该 (地点, 状态) 的 v_target；无状态覆盖时用地点值"""
    v = SITE_STATE_V_TARGET.get((site, state))
    return v if v is not None else SITE_V_TARGET.get(site)

# 汇入点补全表（可选，与 第四章指标计算.py 同一份）：由 汇入点补全.py 生成
MERGE_FIX = {}
_fix_csv = os.path.join(DATA_ROOT, '汇入点补全.csv')
if os.path.exists(_fix_csv):
    _fx = pd.read_csv(_fix_csv)
    MERGE_FIX = {(str(r['数据集']), int(r['车辆ID'])): float(r['补全x(m)'])
                 for _, r in _fx[_fx['采用补全'].astype(str).str.lower().isin(['true', '1'])].iterrows()}
    print(f'汇入点补全表: {len(MERGE_FIX)} 辆（来自 汇入点补全.csv）')

# 场景信息文件回退表：就近找不到时按数据集取这一份（同一合流区共用一个文件）
SCENE_FALLBACK = {}
for _k in ['DJI_0758', 'DJI_0756', 'DJI_0744', 'DJI_0788', 'DJI_0747_DE',
           'DJI_0748_DE', 'DJI_0749_DE', 'DJI_0783_DE', 'DJI_0784_DE', 'DJI_0813_DE']:
    SCENE_FALLBACK[_k] = '广园自由流数据（服务等级AB）/场景信息.txt'
for _k in ['龙潭1435', '龙潭1443', '龙潭1448']:
    SCENE_FALLBACK[_k] = '张凯的数据（上）/场景信息.txt'
SCENE_FALLBACK['location5'] = '数据集/重庆大学数据集location5/场景信息.txt'
SCENE_FALLBACK['RML'] = '数据集/东南大学/RML/RML-7/场景信息.txt'
SCENE_FALLBACK['YTDJ'] = '数据集/东南大学/YTDJ/YTDJ-3/场景信息.txt'


def scene_L(cfg, key):
    """从「场景信息.txt」读取加速车道长度 L（米）。
    查找顺序：数据集目录及一级子目录/上一级目录 → SCENE_FALLBACK 指定文件。
    """
    import glob
    base_name = key if key in SCENE_FALLBACK else key
    cands = []
    folder = cfg.get('folder')
    if folder:
        b = os.path.join(DATA_ROOT, folder)
        cands += glob.glob(os.path.join(b, '场景信息.txt'))
        cands += glob.glob(os.path.join(b, '*', '场景信息.txt'))
    fb = SCENE_FALLBACK.get(base_name)
    if fb:
        cands.append(os.path.join(DATA_ROOT, fb))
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



def _seg_json_scale(seg_info):
    """从分段 JSON 顶点反推它内部用的像素→米比例尺"""
    rs = []
    for s in seg_info.get('segments', []):
        vp, vm = s.get('vertices_pix', []), s.get('vertices_m', [])
        if not vp or not vm or len(vp) != len(vm):
            continue
        for (px, _), (mx, _) in zip(vp, vm):
            if abs(px) > 1 and mx:
                rs.append(mx / px)
    return float(np.median(rs)) if rs else None


def _traj_scale(df):
    if 'x-axis position(pix)' not in df.columns or 'x-axis position(m)' not in df.columns:
        return None
    xp = df['x-axis position(pix)'].values.astype(float)
    xm = df['x-axis position(m)'].values.astype(float)
    m = np.isfinite(xp) & np.isfinite(xm)
    if m.sum() < 10:
        return None
    return float(np.polyfit(xp[m], xm[m], 1)[0])


def rescale_seg_info(seg_info, df, key=''):
    """把分段 JSON 的米制坐标换算到轨迹的坐标系。
    JSON 由标注工具按「像素 × 比例尺」生成，工具未加载标定时会用 fallback
    283/3840=0.073698，广园各套因此比轨迹大 25%。要分析的是轨迹，
    所以一律把分段边界换算到轨迹坐标系，否则两者不可比。
    """
    if not seg_info or not seg_info.get('segments'):
        return seg_info
    k_json, k_traj = _seg_json_scale(seg_info), _traj_scale(df)
    if not k_json or not k_traj or abs(k_json - k_traj) / k_traj <= 0.02:
        return seg_info
    conv = k_traj / k_json
    for s in seg_info['segments']:
        for fld in ('x_min_m', 'x_max_m'):
            if s.get(fld) is not None:
                s[fld] *= conv
        for v in s.get('vertices_m', []):
            v[0] *= conv
        if s.get('length_m'):
            s['length_m'] *= conv
    for c in seg_info.get('cross_sections', []):
        if c.get('x_m') is not None:
            c['x_m'] *= conv
        for fld in ('p1_m', 'p2_m'):
            if c.get(fld):
                c[fld][0] *= conv
    print(f'  （分段JSON比例尺换算到轨迹坐标 ×{conv:.3f}：'
          f'JSON {k_json:.5f} → 轨迹 {k_traj:.5f}）')
    return seg_info


def load_data(folder, file_prefix=None, cfg=None):
    """加载数据。
    外部数据集(cfg带 std_csv/seg_json)：直接读指定文件
    其他数据集：folder + file_prefix glob 匹配
    """
    if cfg and cfg.get('std_csv'):
        csv_path = os.path.join(BASE, cfg['std_csv'])
        seg_path = os.path.join(BASE, cfg.get('seg_json', ''))
        if not os.path.exists(csv_path):
            return None, None
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        segments, cross_sections = [], []
        if os.path.exists(seg_path):
            d = json.load(open(seg_path, encoding='utf-8'))
            segments = d.get('segments', [])
            cross_sections = d.get('cross_sections', [])
        return df, {'segments': segments, 'cross_sections': cross_sections}

    full = os.path.join(DATA_ROOT, folder)
    pattern_csv = f'{file_prefix}*_with_accel.csv' if file_prefix else '*_with_accel.csv'
    pattern_json = f'{file_prefix}*分段*.json' if file_prefix else '*分段*.json'
    csvs = sorted(glob.glob(os.path.join(full, '**', pattern_csv), recursive=True))
    if not csvs:
        return None, None
    df = pd.read_csv(csvs[0], encoding='utf-8-sig')
    jsons = sorted(glob.glob(os.path.join(full, '**', pattern_json), recursive=True))
    segments, cross_sections = [], []
    if jsons:
        d = json.load(open(jsons[0], encoding='utf-8'))
        segments = d.get('segments', [])
        cross_sections = d.get('cross_sections', [])
    return df, {'segments': segments, 'cross_sections': cross_sections}


def get_lane_numbers(df, cfg=None):
    """返回 (匝道车道列表, 目标车道, 主线车道列表)。
    外部数据集用 cfg 显式语义；否则自动判断（最大=匝道，次大=目标，最小两个=主线）
    """
    if cfg and cfg.get('ramp_lanes'):
        return (list(cfg['ramp_lanes']), cfg['target_lane'], list(cfg['mainline_lanes']))
    lanes = sorted(df['LaneID'].dropna().unique())
    return [int(lanes[-1])], int(lanes[-2]), [int(lanes[0]), int(lanes[1])]


def find_merge_point(g, lane_ramp, lane_target):
    """找汇入点：LaneID 从 匝道(单个或列表) 切换到 目标车道。
    lane_ramp: int 或 list[int]
    """
    if isinstance(lane_ramp, (list, tuple, np.ndarray)):
        ramp_set = set(int(x) for x in lane_ramp)
    else:
        ramp_set = {int(lane_ramp)}
    lanes = g['LaneID'].values
    for i in range(1, len(lanes)):
        if int(lanes[i-1]) in ramp_set and int(lanes[i]) == lane_target:
            return i
    return None


def get_seg_x_range(seg_info, seg_name_keyword):
    """从JSON分段里找包含关键词的分段，返回 (x_min, x_max)"""
    for seg in seg_info['segments']:
        if seg_name_keyword in seg.get('name', ''):
            verts = seg.get('vertices_m', [])
            if verts:
                xs = [v[0] for v in verts]
                return min(xs), max(xs)
    return None, None


def compute_mainline_speed(df, vid, seg_info, mainline_lanes=None):
    """② 主线均速：匝道车进入初始操纵段时，主线车道（默认最内侧两条）的平均速度"""
    g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
    # 找初始操纵段的x范围
    x_min, x_max = get_seg_x_range(seg_info, '初始操纵')
    if x_min is None:
        return None
    # 匝道车进入初始操纵段的时刻（车辆x递减，进入时x=x_max；外部数据集x递增则反之）
    x_arr = g['x-axis position(m)'].values
    t_arr = g['Time(s)'].values
    if len(x_arr) == 0:
        return None
    x_decreasing = x_arr[0] > x_arr[-1]
    if x_max < x_arr.min() or x_max > x_arr.max():
        # 车辆没经过该位置，取轨迹开始的时刻
        t_enter = t_arr[0]
    else:
        if x_decreasing:
            t_enter = float(np.interp(x_max, x_arr[::-1], t_arr[::-1]))
        else:
            t_enter = float(np.interp(x_max, x_arr, t_arr))
    # 统计 t_enter±1s 内主线车道速度（外部数据集用 cfg 主线车道，否则最小两个）
    if mainline_lanes is None:
        mainline_lanes = sorted(df['LaneID'].dropna().unique())[:2]
    mask = (df['Time(s)'].between(t_enter - 1.0, t_enter + 1.0)) & \
           (df['LaneID'].isin(mainline_lanes))
    mainline_cars = df[mask]
    if mainline_cars.empty:
        return None
    return round(float(mainline_cars['speed_smooth(km/h)'].mean()), 1)


def classify_traffic_state(mainline_speed, prefix):
    """根据主线均速自动判断交通状态（仅广园数据集启用）。
    龙潭等未启用自动判的数据集，返回 None（沿用 CONFIG 的固定状态）。
    """
    if prefix not in AUTO_STATE_ENABLE or mainline_speed is None:
        return None
    for state, (lo, hi) in AUTO_STATE_THRESH.items():
        if lo <= mainline_speed < hi:
            return state
    return None


def aggregate_acceleration(acc_values, mode=A_MEASURE_MODE):
    """按指定算法聚合逐帧加速度为单个平均加速度。
    mode:
      'net' : abs(mean(a))    净平均（加减速抵消后取绝对值）
      'abs' : mean(abs(a))    绝对值均值（加减速都计入）
      'rms' : sqrt(mean(a²))  均方根（对大加速度更敏感）
    """
    import numpy as np
    a = np.asarray(acc_values, dtype=float)
    if len(a) == 0:
        return None
    if mode == 'abs':
        return round(float(np.mean(np.abs(a))), 3)
    elif mode == 'rms':
        return round(float(np.sqrt(np.mean(a ** 2))), 3)
    else:  # 'net'
        return round(abs(float(np.mean(a))), 3)


def compute_tci(v0_kmh, v_target_kmh, a_ms2, L):
    """④ TCI = (Dacc_need + Dsearch_need + Dmerge_need) / L
    a_ms2: 实测平均加速度 m/s²
    v_target: 主线均速（不减10）
    返回 dict：包含所有中间量（数值，单位 m 或 m/s）
    """
    if v0_kmh is None or v_target_kmh is None or a_ms2 is None or L is None or L <= 0:
        return None
    v0 = v0_kmh / 3.6
    v_target = v_target_kmh / 3.6
    a = a_ms2
    if a <= 0.01:
        a = 0.01   # 防除0
    # Dacc_need = (v_target² - v0²) / (2a)
    if v_target > v0:
        dacc_need = (v_target**2 - v0**2) / (2 * a)
    else:
        dacc_need = 0
    dsearch_need = v0 * TCI_TSEARCH
    dmerge_need = v_target * TCI_TMERGE
    d_total = dacc_need + dsearch_need + dmerge_need
    tci = d_total / L
    return {
        'tci': round(tci, 3),
        'v0_mps': round(v0, 3),
        'v_target_mps': round(v_target, 3),
        'a': round(a, 3),
        'L': L,
        'dacc_need': round(dacc_need, 1),
        'dsearch_need': round(dsearch_need, 1),
        'dmerge_need': round(dmerge_need, 1),
        'd_total': round(d_total, 1),
        't_search': TCI_TSEARCH,
        't_merge': TCI_TMERGE,
    }


def compute_vehicle_metrics(df, vid, seg_info, mainline_speed, prefix, L, lane_cfg=None):
    """对一辆匝道车计算全部指标
    lane_cfg: {'ramp_lanes':[...], 'target_lane':int, 'mainline_lanes':[...]}（外部数据集用）
    """
    ramp_lanes, lt, _ = get_lane_numbers(df, lane_cfg)
    g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
    if len(g) < 10:
        return None
    if len(g) < 2:
        return None

    # 0. 行驶方向：x递增(外部Frenet/部分数据集)或x递减(广园/龙潭)
    x_d = g['x-axis position(m)'].values
    x_decreasing = len(x_d) >= 2 and x_d[0] > x_d[-1]

    # 1. 汇入点
    merge_idx = find_merge_point(g, ramp_lanes, lt)
    if merge_idx is None:
        print(f'  ⚠ V{vid} 未找到汇入点'); return None
    # 汇入点补全（见 汇入点补全.py）：把汇入点后移到「横向归位到目标车道车流」的那一帧
    _fx = MERGE_FIX.get((prefix, int(vid)))
    if _fx is not None:
        _xs = g['x-axis position(m)'].values
        _dd = np.abs(_xs - _fx)
        _j = int(np.argmin(_dd))
        if _j > merge_idx and _dd[_j] <= 3.0:
            merge_idx = _j
    t_merge = float(g.iloc[merge_idx]['Time(s)'])
    x_merge = float(g.iloc[merge_idx]['x-axis position(m)'])
    y_merge = float(g.iloc[merge_idx]['y-axis position(m)'])
    vm = float(g.iloc[merge_idx].get('speed_smooth(km/h)', 0))

    # 2. v0：加速段起始处的速度（加速段起点超出轨迹范围时，用轨迹第一帧速度兜底）
    #    方向相关：x递减(广园)加速段起点=acc_xmax；x递增(location5等)加速段起点=acc_xmin
    v0 = None
    t_v0 = None   # 加速段起点时刻（用于查前/后车此时的速度）
    acc_xmin, acc_xmax = get_seg_x_range(seg_info, '加速')
    x_arr = g['x-axis position(m)'].values
    t_arr = g['Time(s)'].values
    acc_start_x = acc_xmin if (not x_decreasing) else acc_xmax
    if acc_start_x is not None and x_arr.min() <= acc_start_x <= x_arr.max():
        # x 递减时 x_arr 为降序，np.interp 要求升序，须反转后再插值
        if len(x_arr) >= 2 and x_arr[0] > x_arr[-1]:
            t_v0 = float(np.interp(acc_start_x, x_arr[::-1], t_arr[::-1]))
        else:
            t_v0 = float(np.interp(acc_start_x, x_arr, t_arr))
        nearest = np.argmin(np.abs(t_arr - t_v0))
        v0 = float(g.iloc[nearest].get('speed_smooth(km/h)', 0))
    else:
        # 加速段起点不在轨迹范围内 → 用轨迹起点（第一帧）速度兜底
        t_v0 = float(t_arr[0])
        v0 = float(g.iloc[0].get('speed_smooth(km/h)', 0))

    # 3. D_Acc：|加速段起点x - 汇入点x|（距离用绝对值，方向无关）
    d_acc = None
    if acc_start_x is not None:
        d_acc = abs(acc_start_x - x_merge)

    # 4. 速度变化
    vf_tm = round(vm - v0, 1) if v0 is not None else None

    # 5. 主线速差
    delta = round(mainline_speed - vm, 1) if mainline_speed else None

    # 6. v_target = 该地点（该交通状态）主线速度 P85（现算）；a = 实测平均加速度；TCI
    _site = get_site(prefix)
    _state = classify_traffic_state(mainline_speed, prefix) or CONFIG.get(prefix, {}).get('traffic')
    v_target = vt_of(_site, _state)
    if v_target is None:
        v_target = mainline_speed
    # 实测平均加速度：从加速段起点到汇入点之间，按 A_MEASURE_MODE 聚合
    a_measured = None
    if acc_start_x is not None and merge_idx is not None:
        # 方向自适应：x递减时区间[汇入点, 加速段起点]；x递增时区间[加速段起点, 汇入点]
        lo = min(x_merge, acc_start_x)
        hi = max(x_merge, acc_start_x)
        mask_acc = (g['x-axis position(m)'] >= lo) & (g['x-axis position(m)'] <= hi)
        acc_data = g[mask_acc]['acceleration(m/s²)'].dropna()
        if len(acc_data) > 0:
            a_measured = aggregate_acceleration(acc_data.values)
    # TCI 计算：a实测取绝对值；a<0.2 时匀速特征太强，(v_target²-v0²)/(2a) 会爆炸，不计算
    if v0 is not None and a_measured is not None and a_measured >= 0.2:
        tci_res = compute_tci(v0, v_target, a_measured, L)
    else:
        tci_res = None   # a≤0.1：加速段在减速/匀速，TCI 公式不适用
    pm = round(d_acc / L, 2) if (d_acc is not None and L and L > 0) else None

    # 7. 找前后车（同主线车道，同y范围）
    near = df[(df['Time(s)'].between(t_merge - 0.5, t_merge + 0.5)) &
              (df['LaneID'] == lt) & (df['VehicleID'] != vid)].copy()
    front_vid = rear_vid = None
    tg_lead = tg_lag = tg_total = None
    front_v0 = front_vm = None
    rear_v0 = rear_vm = None
    rear_max_decel = None
    rear_dv = None   # 后车速度损失 ΔvF = vF(tm+3s)-vF(tm-2s)

    if not near.empty:
        near['dt'] = (near['Time(s)'] - t_merge).abs()
        snap = near.sort_values('dt').drop_duplicates('VehicleID')
        snap = snap[(snap['y-axis position(m)'] - y_merge).abs() < 8.0]
        snap = snap.sort_values('x-axis position(m)')
        front = snap[snap['x-axis position(m)'] < x_merge]
        rear = snap[snap['x-axis position(m)'] > x_merge]

        # 前车/后车的 v0（匝道车在加速段起点时刻，前/后车的速度）
        def get_speed_at_time(vid_other, t_target):
            """取某车在 t_target 时刻的速度"""
            og = df[df['VehicleID'] == vid_other].sort_values('Time(s)')
            ot = og['Time(s)'].values
            if len(ot) == 0:
                return None
            ni = np.argmin(np.abs(ot - t_target))
            return round(float(og.iloc[ni].get('speed_smooth(km/h)', 0)), 1)

        if not front.empty:
            f = front.iloc[-1]
            front_vid = int(f['VehicleID'])
            fg = df[df['VehicleID'] == front_vid].sort_values('Time(s)')
            fx = fg['x-axis position(m)'].values
            ft = fg['Time(s)'].values
            if len(fx) > 0 and x_merge >= fx.min() and x_merge <= fx.max():
                # 插值方向随前车 x 方向：x递减用倒序，x递增用正序
                if len(fx) >= 2 and fx[0] > fx[-1]:
                    t_front = float(np.interp(x_merge, fx[::-1], ft[::-1]))
                else:
                    t_front = float(np.interp(x_merge, fx, ft))
                tg_lead_val = abs(t_front - t_merge)
                if tg_lead_val <= 6.0:
                    tg_lead = round(tg_lead_val, 2)
                    front_v0 = get_speed_at_time(front_vid, t_v0) if t_v0 is not None else None
                    front_vm = get_speed_at_time(front_vid, t_merge)
                else:
                    # 超过6秒，不统计前车
                    front_vid = None
            else:
                front_vid = None

        if not rear.empty:
            r = rear.iloc[0]
            rear_vid = int(r['VehicleID'])
            rg = df[df['VehicleID'] == rear_vid].sort_values('Time(s)')
            rx = rg['x-axis position(m)'].values
            rt = rg['Time(s)'].values
            if len(rx) > 0 and x_merge >= rx.min() and x_merge <= rx.max():
                if len(rx) >= 2 and rx[0] > rx[-1]:
                    t_rear = float(np.interp(x_merge, rx[::-1], rt[::-1]))
                else:
                    t_rear = float(np.interp(x_merge, rx, rt))
                tg_lag_val = abs(t_rear - t_merge)
                if tg_lag_val <= 6.0:
                    tg_lag = round(tg_lag_val, 2)
                    rear_v0 = get_speed_at_time(rear_vid, t_v0) if t_v0 is not None else None
                    rear_vm = get_speed_at_time(rear_vid, t_merge)
                    # 后车汇入后5秒最大减速度
                    rear_after = rg[(rg['Time(s)'] >= t_merge) & (rg['Time(s)'] <= t_merge + 5)]
                    if len(rear_after) > 5:
                        rear_max_decel = round(float(rear_after['acceleration(m/s²)'].min()), 2)
                    # 后车速度损失 ΔvF = vF(tm+3s) - vF(tm-2s)
                    v_before = get_speed_at_time(rear_vid, t_merge - 2)
                    v_after = get_speed_at_time(rear_vid, t_merge + 3)
                    if v_before is not None and v_after is not None:
                        rear_dv = round(v_after - v_before, 2)
                    else:
                        rear_dv = None
                else:
                    # 超过6秒，不统计后车
                    rear_vid = None
            else:
                rear_vid = None

        tg_total = round(tg_lead + tg_lag, 2) if (tg_lead is not None and tg_lag is not None) else None

    return {
        '匝道车': {
            'vid': vid, 'v0': round(v0, 1) if v0 else None, 'vm': round(vm, 1),
            'vf_tm': vf_tm, 'delta': delta, 'd_acc': round(d_acc, 1) if d_acc else None,
            'pm': pm, 'tg_lead': tg_lead, 'tg_lag': tg_lag, 'tg_total': tg_total,
            'tci': tci_res['tci'] if tci_res else None,
            'mainline_speed': mainline_speed, 'v_target': v_target,
            'a_measured': a_measured,
            # TCI 中间量
            'v0_mps': tci_res['v0_mps'] if tci_res else None,
            'v_target_mps': tci_res['v_target_mps'] if tci_res else None,
            'dacc_need': tci_res['dacc_need'] if tci_res else None,
            'dsearch_need': tci_res['dsearch_need'] if tci_res else None,
            'dmerge_need': tci_res['dmerge_need'] if tci_res else None,
            'd_total': tci_res['d_total'] if tci_res else None,
            'L': tci_res['L'] if tci_res else None,
            't_search': tci_res['t_search'] if tci_res else None,
            't_merge': tci_res['t_merge'] if tci_res else None,
        },
        '前车': {'vid': front_vid, 'v0': front_v0, 'vm': front_vm},
        '后车': {'vid': rear_vid, 'v0': rear_v0, 'vm': rear_vm, 'max_decel': rear_max_decel,
               'dvF': rear_dv},
    }


def write_main_table_by_state(wb, all_results):
    """按交通状态分 sheet 写入主表（3行/车：匝道/前车/后车），TCI 中间量用 Excel 公式。
    列布局（共26列，A-Z）：
      A 数据集 | B 角色 | C 车辆ID
      D v0(km/h) | E vm(km/h) | F vF_tm | G 主线速差Δ | H D_Acc(m) | I Pm
      J TG_lead | K TG_lag | L TG_total | M 后车最大减速
      [TCI输入-黄] N v_target | O a实测 | P L(m) | Q T_search | R T_merge
      [TCI公式-绿] S v0(m/s) | T v_target(m/s) | U Dacc_need | V Dsearch_need | W Dmerge_need | X D_total
      [TCI结果-橙] Y TCI
    公式（行 r）：
      S = D/3.6 ; T = N/3.6
      U = IF(T>S, (T²-S²)/(2·MAX(O,0.01)), 0)
      V = S·Q ; W = T·R ; X = U+V+W ; Y = X/P
    """
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    # 样式
    header_fill = PatternFill('solid', fgColor='4472C4')
    header_font = Font(color='FFFFFF', bold=True, size=11)
    center = Alignment(horizontal='center', vertical='center')
    thin = Side(border_style='thin', color='BBBBBB')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    input_fill = PatternFill('solid', fgColor='FFF2CC')    # 浅黄=输入
    calc_fill = PatternFill('solid', fgColor='E2EFDA')     # 浅绿=公式
    tci_fill = PatternFill('solid', fgColor='FCE4D6')      # 浅橙=TCI结果
    # 分组小标题（合并第一行）
    group_fill = PatternFill('solid', fgColor='D9E1F2')

    headers = ['数据集', '角色', '车辆ID',
               'v0(km/h)', 'vm(km/h)', 'vF_tm', '主线速差Δ', 'D_Acc(m)', 'Pm',
               'TG_lead(s)', 'TG_lag(s)', 'TG_total(s)', '后车最大减速',
               'v_target(km/h)', 'a实测(m/s²)', 'L(m)', 'T_search(s)', 'T_merge(s)',
               'v0(m/s)', 'v_target(m/s)', 'Dacc_need(m)', 'Dsearch_need(m)',
               'Dmerge_need(m)', 'D_total(m)', 'TCI']
    # 26 列：A(1) .. Z(26) → 但只有 25 列，最后是 Y(25)
    n_cols = len(headers)  # 25

    # 按交通状态分组（保持顺序）
    state_order = ['自由流', '饱和流', '拥堵流']
    # 每个 sheet 的车辆数（匝道车 = 一个车组）
    def _is_ramp(r):
        return r['角色'] == '匝道汇入车'

    # 先清空旧 sheet（行车指标表 / TCI计算 / 默认Sheet / 各状态 sheet / 说明）
    for sn in ['行车指标表', 'TCI计算', 'Sheet', '说明'] + state_order:
        if sn in wb.sheetnames:
            del wb[sn]

    for state in state_order:
        state_rows = [r for r in all_results if r['交通状态'] == state]
        if not state_rows:
            continue
        # 找该状态的所有匝道车行（作为每辆车组的起点）
        ramp_idx = [i for i, r in enumerate(state_rows) if _is_ramp(r)]

        ws = wb.create_sheet(state)
        # 表头
        ws.append(headers)
        for c in range(1, n_cols + 1):
            cell = ws.cell(1, c)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = center
            cell.border = border

        # 写入数据（每辆匝道车 + 紧随其后的前/后车）
        # state_rows 已经按匝道车→前车→后车顺序排列（main 里就是这么 append 的）
        # 但保险起见，按 ramp_idx 分组
        groups = []
        for k, ri in enumerate(ramp_idx):
            end = ramp_idx[k + 1] if k + 1 < len(ramp_idx) else len(state_rows)
            groups.append(state_rows[ri:end])

        excel_row = 2
        n_ramp = 0
        for grp in groups:
            for r in grp:
                # 基础列 A-M
                ws.cell(excel_row, 1, r['数据集'])
                ws.cell(excel_row, 2, r['角色'])
                ws.cell(excel_row, 3, r['车辆ID'])
                ws.cell(excel_row, 4, r['v0(km/h)'])
                ws.cell(excel_row, 5, r['vm(km/h)'])
                ws.cell(excel_row, 6, r['vF_tm'])
                ws.cell(excel_row, 7, r['主线速差Δ'])
                ws.cell(excel_row, 8, r['D_Acc(m)'])
                ws.cell(excel_row, 9, r['Pm'])
                ws.cell(excel_row, 10, r['TG_lead(s)'])
                ws.cell(excel_row, 11, r['TG_lag(s)'])
                ws.cell(excel_row, 12, r['TG_total(s)'])
                ws.cell(excel_row, 13, r['后车最大减速'])

                is_ramp = _is_ramp(r)
                if is_ramp:
                    # TCI 输入列 N-R
                    ws.cell(excel_row, 14, r['v_target'])
                    ws.cell(excel_row, 15, r['a实测'])
                    ws.cell(excel_row, 16, r['L(m)'])
                    ws.cell(excel_row, 17, r['T_search(s)'])
                    ws.cell(excel_row, 18, r['T_merge(s)'])
                    # TCI 公式列 S-Y
                    rr = excel_row
                    ws.cell(rr, 19, f'=D{rr}/3.6')                                   # v0 m/s
                    ws.cell(rr, 20, f'=N{rr}/3.6')                                   # v_target m/s
                    ws.cell(rr, 21, f'=IF(T{rr}>S{rr},(T{rr}^2-S{rr}^2)/(2*MAX(O{rr},0.01)),0)')  # Dacc
                    ws.cell(rr, 22, f'=S{rr}*Q{rr}')                                 # Dsearch = v0·T_search
                    ws.cell(rr, 23, f'=T{rr}*R{rr}')                                 # Dmerge = v_target·T_merge
                    ws.cell(rr, 24, f'=U{rr}+V{rr}+W{rr}')                           # D_total
                    ws.cell(rr, 25, f'=X{rr}/P{rr}')                                 # TCI = D_total / L
                    n_ramp += 1
                # 前/后车行 TCI 列留空
                excel_row += 1

        # ── 样式：着色 + 边框 + 对齐 + 数字格式 ──
        for row in range(2, excel_row):
            for c in range(1, n_cols + 1):
                cell = ws.cell(row, c)
                cell.alignment = center
                cell.border = border
                if c in range(14, 19):       # N-R 输入列
                    cell.fill = input_fill
                elif c in range(19, 25):     # S-X 中间公式
                    cell.fill = calc_fill
                elif c == 25:                # Y TCI 结果
                    cell.fill = tci_fill
                    cell.font = Font(bold=True)
            # 数字精度
            for c in [4, 5, 6, 7, 8, 9, 14, 19, 20, 21, 22, 23, 24]:
                ws.cell(row, c).number_format = '0.0'
            ws.cell(row, 15).number_format = '0.000'
            ws.cell(row, 16).number_format = '0'
            ws.cell(row, 25).number_format = '0.000'

        # 列宽
        widths = [22, 10, 8, 9, 9, 7, 9, 9, 6, 10, 10, 10, 11,
                  12, 11, 7, 10, 10, 9, 12, 12, 13, 13, 12, 9]
        for i, w in enumerate(widths):
            ws.column_dimensions[get_column_letter(i + 1)].width = w

        # 冻结表头 + 前3列
        ws.freeze_panes = 'D2'
        print(f'  ✓ sheet「{state}」：{n_ramp} 辆车 × 3行 = {excel_row - 2} 行')

    # ── 说明 sheet ──
    sn = '说明'
    if sn in wb.sheetnames:
        del wb[sn]
    ws = wb.create_sheet(sn)
    ws.cell(1, 1, 'TCI 计算公式说明').font = Font(bold=True, size=13)
    notes = [
        '',
        '颜色含义：',
        '  🟡 浅黄 = 输入参数（可修改）；🟢 浅绿 = 自动计算中间量；🟠 浅橙 = TCI 最终结果',
        '',
        '公式（行号为 r）：',
        '  v0(m/s)        = v0(km/h) / 3.6',
        '  v_target(m/s)  = v_target(km/h) / 3.6',
        '  Dacc_need      = IF(v_target>v0, (v_target² - v0²) / (2·a), 0)   ← a 防除零取 MAX(a, 0.01)',
        '  Dsearch_need   = v0(m/s) × T_search',
        '  Dmerge_need    = v_target(m/s) × T_merge',
        '  D_total        = Dacc_need + Dsearch_need + Dmerge_need',
        '  TCI            = D_total / L',
        '',
        '修改任意黄色单元格（如 a 实测、T_search、L），所有绿色和橙色格子会自动重算。',
    ]
    for k, note in enumerate(notes, start=2):
        ws.cell(k, 1, note)
    ws.column_dimensions['A'].width = 90


def main():
    print(f'v_target（按当前数据现算）: {SITE_V_TARGET}'
          + (f' | 状态覆盖 {SITE_STATE_V_TARGET}' if SITE_STATE_V_TARGET else ''))
    # L 值：优先用环境变量（便于自动化/后台），否则弹窗
    L_guangyuan = os.environ.get('L_GUANGYUAN')
    L_longtan = os.environ.get('L_LONGTAN')
    if L_guangyuan and L_longtan:
        L_guangyuan = float(L_guangyuan)
        L_longtan = float(L_longtan)
        root = None
        print(f'L(环境变量): 广园={L_guangyuan}m, 龙潭={L_longtan}m')
    else:
        root = tk.Tk(); root.withdraw()
        L_guangyuan = simpledialog.askfloat('广园加速车道长度',
            '广园数据（0744/0749/0758）\n请输入加速车道总长度 L（米）：',
            parent=root, minvalue=1.0)
        L_longtan = simpledialog.askfloat('龙潭加速车道长度',
            '龙潭数据（1435/1443/1448）\n请输入加速车道总长度 L（米）：',
            parent=root, minvalue=1.0)

    L_values = {}
    for key in CONFIG:
        L_values[key] = L_longtan if '龙潭' in key else L_guangyuan

    # 逐个数据集选匝道车：CONFIG 预设非空就用预设；空则自动查找全部成功汇入的匝道车
    selected_vids = {}
    for key, cfg in CONFIG.items():
        if cfg.get('ramp_vids'):  # 已预设，直接用
            selected_vids[key] = cfg['ramp_vids']
            continue
        # 自动查找
        df_tmp, _ = load_data(cfg.get('folder'), cfg.get('file_prefix'), cfg)
        if df_tmp is None or 'LaneID' not in df_tmp.columns:
            selected_vids[key] = []
            continue
        ramp_lanes, target_lane, _ = get_lane_numbers(df_tmp, cfg)
        ramp_vids = []
        for vid in df_tmp[df_tmp['LaneID'].isin(ramp_lanes)]['VehicleID'].unique():
            g = df_tmp[df_tmp['VehicleID'] == vid].sort_values('Time(s)')
            if find_merge_point(g, ramp_lanes, target_lane) is not None:
                ramp_vids.append(int(vid))
        selected_vids[key] = sorted(ramp_vids)
        print(f'  [{key}] 自动找到 {len(ramp_vids)} 辆成功汇入的匝道车')
    if root is not None:
        root.destroy()

    if os.path.exists(TABLE_PATH):
        wb = load_workbook(TABLE_PATH)
    else:
        # 模板缺失时新建一个空白工作簿
        from openpyxl import Workbook
        wb = Workbook()
        # 默认 Sheet 会被 write_main_table_by_state 清理掉
        print(f'⚠ 未找到 表格.xlsx，将新建分状态 sheet')
    all_results = []   # 汇总所有车的结果

    for key, cfg in CONFIG.items():
        print(f'\n=== {key} ({cfg["traffic"]}) ===')
        df, seg_info = load_data(cfg.get('folder'), cfg.get('file_prefix'), cfg)
        if df is None:
            print('  ⚠ 数据未找到'); continue
        # 轨迹比例尺修正（个别数据集轨迹转换用错标定）
        fix = traj_scale_fix(key, cfg)
        if fix and 'x-axis position(m)' in df.columns:
            df['x-axis position(m)'] = df['x-axis position(m)'] * fix
            df['y-axis position(m)'] = df['y-axis position(m)'] * fix
            if 'speed_smooth(km/h)' in df.columns:
                df['speed_smooth(km/h)'] = df['speed_smooth(km/h)'] * fix
            if 'acceleration(m/s²)' in df.columns:
                df['acceleration(m/s²)'] = df['acceleration(m/s²)'] * fix
            print(f'  （轨迹比例尺修正 ×{fix:.4f}）')
        # 分段 JSON 的米坐标换算到轨迹坐标系（否则两者不可比）
        seg_info = rescale_seg_info(seg_info, df, key)
        if 'LaneID' not in df.columns:
            print('  ⚠ 无 LaneID'); continue
        ramp_lanes, target_lane, mainline_lanes = get_lane_numbers(df, cfg)
        vids = selected_vids.get(key, [])

        if not vids:
            print(f'  未指定匝道车，跳过'); continue

        L = cfg.get('L') or L_values.get(key)
        # L 以「场景信息.txt」为准（同地点共用一份，见 SCENE_FALLBACK）
        L_scene, scene_f = scene_L(cfg, key)
        if L_scene and abs(L_scene - L) > 0.5:
            print(f'  L: 场景信息 {L_scene:g}m（原 {L:g}m，采用场景信息）')
        if L_scene:
            L = L_scene
        lane_cfg = {'ramp_lanes': ramp_lanes, 'target_lane': target_lane,
                    'mainline_lanes': mainline_lanes}
        for vid in vids:
            if vid not in df['VehicleID'].values:
                print(f'  ⚠ V{vid} 不存在'); continue

            mainline_speed = compute_mainline_speed(df, vid, seg_info, mainline_lanes)
            result = compute_vehicle_metrics(df, vid, seg_info, mainline_speed, key, L,
                                             lane_cfg=lane_cfg)
            if result is None:
                print(f'  ⚠ V{vid} 无法计算'); continue

            r = result['匝道车']
            # 自动判交通状态（广园数据集按主线均速判，龙潭沿用 CONFIG）
            state = classify_traffic_state(mainline_speed, key) or cfg['traffic']
            print(f'  V{vid} [{state}]: v0={r["v0"]} vm={r["vm"]} Δ={r["delta"]} '
                  f'主线均速={mainline_speed} D_Acc={r["d_acc"]}m '
                  f'TG_lead={r["tg_lead"]} TG_lag={r["tg_lag"]} TCI={r["tci"]}')
            if result['前车']['vid']:
                print(f'    前车 V{result["前车"]["vid"]}: v0={result["前车"]["v0"]}')
            if result['后车']['vid']:
                print(f'    后车 V{result["后车"]["vid"]}: v0={result["后车"]["v0"]} 减速={result["后车"]["max_decel"]}')

            # 汇总到列表（3行：匝道车/前车/后车）
            all_results.append({
                '数据集': key, '交通状态': state, '地点': get_site(key), '角色': '匝道汇入车',
                '车辆ID': vid,
                'v0(km/h)': r['v0'], 'vm(km/h)': r['vm'], 'vF_tm': r['vf_tm'],
                '主线均速': r['mainline_speed'], '主线速差Δ': r['delta'],
                'D_Acc(m)': r['d_acc'], 'Pm': r['pm'],
                'TG_lead(s)': r['tg_lead'], 'TG_lag(s)': r['tg_lag'], 'TG_total(s)': r['tg_total'],
                '后车最大减速': None,
                '后车速度损失ΔvF': None,
                'v_target': r['v_target'], 'a实测': r['a_measured'],
                'L(m)': r['L'], 'T_search(s)': r['t_search'], 'T_merge(s)': r['t_merge'],
                'v0(m/s)': r['v0_mps'], 'v_target(m/s)': r['v_target_mps'],
                'Dacc_need(m)': r['dacc_need'], 'Dsearch_need(m)': r['dsearch_need'],
                'Dmerge_need(m)': r['dmerge_need'], 'D_total(m)': r['d_total'],
                'TCI': r['tci'],
            })
            # 前车行 / 后车行（不参与TCI，只留速度）
            empty_tci = {k: None for k in [
                'v_target', 'a实测', 'L(m)', 'T_search(s)', 'T_merge(s)',
                'v0(m/s)', 'v_target(m/s)', 'Dacc_need(m)', 'Dsearch_need(m)',
                'Dmerge_need(m)', 'D_total(m)', 'TCI']}
            if result['前车']['vid']:
                all_results.append({
                    '数据集': key, '交通状态': state, '地点': get_site(key), '角色': '汇入车前车',
                    '车辆ID': result['前车']['vid'],
                    'v0(km/h)': result['前车']['v0'], 'vm(km/h)': result['前车']['vm'],
                    'vF_tm': None, '主线均速': None, '主线速差Δ': None,
                    'D_Acc(m)': None, 'Pm': None,
                    'TG_lead(s)': None, 'TG_lag(s)': None, 'TG_total(s)': None,
                    '后车最大减速': None,
                    '后车速度损失ΔvF': None,
                    **empty_tci,
                })
            if result['后车']['vid']:
                all_results.append({
                    '数据集': key, '交通状态': state, '地点': get_site(key), '角色': '汇入车后车',
                    '车辆ID': result['后车']['vid'],
                    'v0(km/h)': result['后车']['v0'], 'vm(km/h)': result['后车']['vm'],
                    'vF_tm': None, '主线均速': None, '主线速差Δ': None,
                    'D_Acc(m)': None, 'Pm': None,
                    'TG_lead(s)': None, 'TG_lag(s)': None, 'TG_total(s)': None,
                    '后车最大减速': result['后车']['max_decel'],
                    '后车速度损失ΔvF': result['后车']['dvF'],
                    **empty_tci,
                })

    # ── 按交通状态分 sheet 写主表（含 TCI 公式）──
    write_main_table_by_state(wb, all_results)
    wb.save(OUT_PATH)

    # 汇总输出 CSV（固定文件名，覆盖旧版）
    if all_results:
        summary = pd.DataFrame(all_results)
        csv_path = os.path.join(BASE, '各种行车指标_汇总.csv')
        summary.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f'\n✓ 汇总CSV已保存: {csv_path}（{len(summary)}行）')
        # 简洁打印
        ramp = summary[summary['角色'] == '匝道汇入车']
        cols = ['数据集', '车辆ID', 'v0(km/h)', 'vm(km/h)', '主线均速', 'a实测', 'TCI']
        print(ramp[cols].to_string(index=False))

    print(f'\n✓ Excel已保存: {OUT_PATH}')


if __name__ == '__main__':
    main()
