# -*- coding: utf-8 -*-
"""
断面穿越分析工具
----------------
从无人机轨迹数据计算宏观交通流指标：
  1. 车头时距 h（秒）：同车道相邻车穿越同一断面的时间差
  2. 车头间距 d（米）：同一时刻同车道相邻车的 x 距离差
  3. 加速度指标：A_O（加速段平均加速度）、A_M（最大加速度）、D_Acc（加速距离）

数据源：
  - 加速度结果 *_with_accel.csv
  - 分段 JSON（含 cross_sections 断面位置 + segments 分段x范围）

断面JSON格式（cross_sections 字段，支持两点连线格式）：
  "cross_sections": [
    {"name":"断面1", "p1_pix":[x,y], "p2_pix":[x,y], "p1_m":[xm,ym], "p2_m":[xm,ym], "x_m":150.0}
  ]
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 12

LANE_COLORS = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c', 4: '#d62728', 5: '#9467bd'}
LANE_NAMES = {1: '车道1', 2: '车道2', 3: '车道3', 4: '车道4', 5: '匝道(5)'}
FF_THRESHOLD = 3.0   # 自由流/车队分界（秒）


def load_datasets(folder):
    pattern = os.path.join(folder, '**', '*_with_accel.csv')
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(folder, '*_with_accel.csv')))
    result = {}
    for f in files:
        name = os.path.basename(f).replace('_with_accel.csv', '')
        result[name] = pd.read_csv(f, encoding='utf-8-sig')
    return result


def load_cross_sections(json_path):
    """从分段 JSON 读断面列表。返回 [(name, x_m), ...]"""
    if not json_path or not os.path.exists(json_path):
        return []
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    cs = data.get('cross_sections', [])
    return [(c['name'], float(c['x_m'])) for c in cs]


def load_segments_xrange(json_path):
    """从分段 JSON 读各分段的 x 范围。返回 {name: (x_min, x_max)}"""
    if not json_path or not os.path.exists(json_path):
        return {}
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    result = {}
    for seg in data.get('segments', []):
        verts = seg.get('vertices_m', [])
        if verts:
            xs = [v[0] for v in verts]
            result[seg['name']] = (min(xs), max(xs))
    return result


# ── 断面穿越时刻提取 ──────────────────────────────────

def find_crossing_time(g, x_section):
    """对单辆车轨迹，求 x = x_section 的穿越时刻。车辆 x 单调递减。"""
    t = g['Time(s)'].values
    x = g['x-axis position(m)'].values
    if x_section < x.min() or x_section > x.max():
        return None
    t_cross = float(np.interp(x_section, x[::-1], t[::-1]))
    nearest = np.argmin(np.abs(t - t_cross))
    speed_col = 'speed_smooth(km/h)' if 'speed_smooth(km/h)' in g.columns else None
    speed = float(g.iloc[nearest][speed_col]) if speed_col else 0.0
    lane = int(g.iloc[nearest]['LaneID']) if 'LaneID' in g.columns else 0
    return t_cross, speed, lane


def extract_crossings(df, x_section):
    """提取所有车辆穿过某断面的时刻。"""
    rows = []
    for vid, g in df.groupby('VehicleID'):
        if len(g) < 5:
            continue
        g = g.sort_values('Time(s)')
        res = find_crossing_time(g, x_section)
        if res is None:
            continue
        t_cross, speed, lane = res
        rows.append({'VehicleID': int(vid), 't_cross': t_cross,
                     'speed': speed, 'lane': lane})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values('t_cross').reset_index(drop=True)


# ── 指标1：车头时距 ───────────────────────────────────

def compute_headway(cross_df):
    rows = []
    for lane, g in cross_df.groupby('lane'):
        g = g.sort_values('t_cross').reset_index(drop=True)
        if len(g) < 2:
            continue
        for i in range(1, len(g)):
            h = g.iloc[i]['t_cross'] - g.iloc[i - 1]['t_cross']
            rows.append({'lane': int(lane),
                         'front_vid': int(g.iloc[i - 1]['VehicleID']),
                         'rear_vid': int(g.iloc[i]['VehicleID']),
                         'headway_s': float(h),
                         'is_FF': h >= FF_THRESHOLD})
    return pd.DataFrame(rows)


def plot_headway_dist(headway_df, section_name, out_path):
    """车头时距分布图：每条车道单独一个子图"""
    if headway_df.empty:
        return
    lanes = sorted(headway_df['lane'].unique())
    n = len(lanes)
    if n == 0: return
    # 每行最多3个子图
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)
    for i, lane in enumerate(lanes):
        ax = axes[i // ncols][i % ncols]
        data = headway_df[headway_df['lane'] == lane]['headway_s']
        color = LANE_COLORS.get(int(lane), '#888')
        name = LANE_NAMES.get(int(lane), f'车道{lane}')
        ax.hist(data, bins=25, color=color, alpha=0.7,
                range=(0, min(15, float(data.max()) if len(data) else 15)))
        ax.axvline(FF_THRESHOLD, color='red', linestyle='--', linewidth=1.5)
        ax.set_xlabel('车头时距 (秒)', fontsize=12)
        ax.set_ylabel('频次', fontsize=12)
        ax.set_title(f'{name} (n={len(data)}, 中位{data.median():.1f}s)', fontsize=13)
        ax.grid(True, linestyle='--', alpha=0.3)
    # 隐藏多余的子图
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    fig.suptitle(f'车头时距分布 - {section_name}', fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def headway_stats(headway_df, section_name):
    if headway_df.empty:
        return pd.DataFrame()
    rows = []
    for lane in sorted(headway_df['lane'].unique()):
        data = headway_df[headway_df['lane'] == lane]['headway_s']
        rows.append({
            '断面': section_name,
            '车道': LANE_NAMES.get(int(lane), f'车道{lane}'),
            '样本数': len(data),
            '均值': round(data.mean(), 2),
            '中位数': round(data.median(), 2),
            '最小值': round(data.min(), 2),
            '最大值': round(data.max(), 2),
            'FF占比(h≥3s)': f'{(data >= FF_THRESHOLD).mean() * 100:.1f}%',
        })
    return pd.DataFrame(rows)


# ── 指标2：车头间距 ───────────────────────────────────

def compute_spacing(df, x_section, t_window=0.5, y_tol=8.0):
    """车头间距：基于断面穿越时刻的瞬时快照。
    每当一辆车穿过断面，记录此刻它与同车道（同y）前车的距离。
    每辆车只贡献1个样本（避免重复采样）。
    """
    if 'LaneID' not in df.columns:
        return pd.DataFrame()
    # 先算每辆车的穿越时刻（复用 extract_crossings 的逻辑）
    cross_rows = []
    for vid, g in df.groupby('VehicleID'):
        if len(g) < 5:
            continue
        g = g.sort_values('Time(s)')
        x = g['x-axis position(m)'].values
        if x_section < x.min() or x_section > x.max():
            continue
        t_arr = g['Time(s)'].values
        t_cross = float(np.interp(x_section, x[::-1], t_arr[::-1]))
        nearest = np.argmin(np.abs(t_arr - t_cross))
        y_cross = float(g.iloc[nearest]['y-axis position(m)'])
        lane = int(g.iloc[nearest]['LaneID'])
        cross_rows.append({'vid': int(vid), 't_cross': t_cross,
                           'x_cross': x_section, 'y_cross': y_cross, 'lane': lane})
    if not cross_rows:
        return pd.DataFrame()
    cross_df = pd.DataFrame(cross_rows)
    # 对每辆车的穿越时刻，找同车道（同y）的前车
    rows = []
    for _, r in cross_df.iterrows():
        t_c, y_c, lane, vid = r['t_cross'], r['y_cross'], r['lane'], r['vid']
        # 在 t_c±t_window 找同车道且同y的车
        near = df[(df['Time(s)'].between(t_c - t_window, t_c + t_window)) &
                  (df['LaneID'] == lane) &
                  ((df['y-axis position(m)'] - y_c).abs() < y_tol) &
                  (df['VehicleID'] != vid)].copy()
        if near.empty:
            continue
        # 每辆车取最接近 t_c 的一帧
        near['dt'] = (near['Time(s)'] - t_c).abs()
        snap = near.sort_values('dt').drop_duplicates('VehicleID')
        # 前车：x<x_section（车辆x递减，前方x更小），取最近的
        front = snap[snap['x-axis position(m)'] < x_section]
        if front.empty:
            continue
        f = front.iloc[-1]   # 前方最近
        d = x_section - float(f['x-axis position(m)'])
        if 1 < d < 200:
            rows.append({'lane': int(lane), 'spacing_m': float(d),
                         't': float(t_c), 'front_vid': int(f['VehicleID']),
                         'rear_vid': int(vid)})
    return pd.DataFrame(rows)


def plot_spacing_dist(spacing_df, section_name, out_path):
    """车头间距分布图：每条车道单独一个子图"""
    if spacing_df.empty:
        return
    lanes = sorted(spacing_df['lane'].unique())
    n = len(lanes)
    if n == 0: return
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)
    for i, lane in enumerate(lanes):
        ax = axes[i // ncols][i % ncols]
        data = spacing_df[spacing_df['lane'] == lane]['spacing_m']
        color = LANE_COLORS.get(int(lane), '#888')
        name = LANE_NAMES.get(int(lane), f'车道{lane}')
        ax.hist(data, bins=25, color=color, alpha=0.7,
                range=(0, min(120, float(data.max()) if len(data) else 120)))
        ax.set_xlabel('车头间距 (米)', fontsize=12)
        ax.set_ylabel('频次', fontsize=12)
        ax.set_title(f'{name} (n={len(data)}, 中位{data.median():.1f}m)', fontsize=13)
        ax.grid(True, linestyle='--', alpha=0.3)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    fig.suptitle(f'车头间距分布 - {section_name}', fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def spacing_stats(spacing_df, section_name):
    if spacing_df.empty:
        return pd.DataFrame()
    rows = []
    for lane in sorted(spacing_df['lane'].unique()):
        data = spacing_df[spacing_df['lane'] == lane]['spacing_m']
        rows.append({
            '断面': section_name,
            '车道': LANE_NAMES.get(int(lane), f'车道{lane}'),
            '样本数': len(data),
            '均值': round(data.mean(), 1),
            '中位数': round(data.median(), 1),
            '最小值': round(data.min(), 1),
            '最大值': round(data.max(), 1),
        })
    return pd.DataFrame(rows)


# ── 指标3：加速度指标（仅匝道车，论文定义）──────────

def compute_accel_metrics(df, seg_name, x_min, x_max):
    """计算匝道车的加速度指标（论文定义）。
    只统计发生汇入的匝道车（LaneID 从匝道→主线）。
    D_Acc = 加速段起点x - 该车汇入点x（每辆车不同）。
    A_O = 该车从加速段起点到汇入点的平均加速度。
    A_M = 该范围内的最大加速度。
    """
    if 'LaneID' not in df.columns:
        return pd.DataFrame()
    # 自动检测匝道和主线车道编号
    lanes_sorted = sorted(df['LaneID'].dropna().unique())
    if len(lanes_sorted) < 2:
        return pd.DataFrame()
    lane_ramp = int(lanes_sorted[-1])      # 最大=匝道
    lane_target = int(lanes_sorted[-2])    # 次大=主线目标

    rows = []
    ramp_vids = df[df['LaneID'] == lane_ramp]['VehicleID'].unique()
    for vid in ramp_vids:
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        if len(g) < 10:
            continue
        lanes = g['LaneID'].values
        # 找汇入点：LaneID 第一次从 ramp→target
        merge_idx = None
        for i in range(1, len(lanes)):
            if lanes[i - 1] == lane_ramp and lanes[i] == lane_target:
                merge_idx = i; break
        if merge_idx is None:
            continue   # 未汇入，跳过
        # 汇入点的 x
        x_merge = float(g.iloc[merge_idx]['x-axis position(m)'])
        # D_Acc = 加速段起点x - 汇入点x（车辆x递减，起点x更大）
        d_acc = x_max - x_merge if x_merge < x_max else 0
        if d_acc < 0:
            continue   # 汇入点在加速段之前，不合理，跳过
        # 取从加速段起点到汇入点之间的数据算 A_O / A_M
        mask = (g['x-axis position(m)'] >= x_merge) & (g['x-axis position(m)'] <= x_max)
        seg_data = g[mask]
        if len(seg_data) < 2:
            seg_data = g.iloc[max(0, merge_idx - 30):merge_idx + 1]  # 退而取汇入前30帧
        acc = seg_data['acceleration(m/s²)'].dropna()
        if len(acc) == 0:
            continue
        rows.append({
            'VehicleID': int(vid), '分段': seg_name,
            'A_O(平均加速度)': round(float(acc.mean()), 3),
            'A_M(最大加速度)': round(float(acc.max()), 3),
            'A_min(最小加速度)': round(float(acc.min()), 3),
            'D_Acc(加速距离m)': round(d_acc, 1),
            '汇入点x(m)': round(x_merge, 1),
            '加速段起点x(m)': round(float(x_max), 1),
            '汇入速度(km/h)': round(float(g.iloc[merge_idx].get('speed_smooth(km/h)', 0)), 1),
            '帧数': len(seg_data),
        })
    return pd.DataFrame(rows)


def plot_accel_scatter(accel_df, seg_name, out_path):
    if accel_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    # 左图：D_Acc vs A_O
    ax = axes[0]
    ax.scatter(accel_df['D_Acc(加速距离m)'], accel_df['A_O(平均加速度)'],
               c='#1f77b4', s=40, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_xlabel('加速距离 D_Acc (米)', fontsize=14)
    ax.set_ylabel('平均加速度 A_O (m/s²)', fontsize=14)
    ax.set_title(f'{seg_name} (n={len(accel_df)})', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.3)
    # 右图：D_Acc 分布直方图
    ax2 = axes[1]
    ax2.hist(accel_df['D_Acc(加速距离m)'], bins=20, color='#4CAF50', alpha=0.7)
    ax2.axvline(accel_df['D_Acc(加速距离m)'].median(), color='red', linestyle='--',
                label=f'中位{accel_df["D_Acc(加速距离m)"].median():.1f}m')
    ax2.set_xlabel('加速距离 D_Acc (米)', fontsize=14)
    ax2.set_ylabel('频次', fontsize=14)
    ax2.set_title(f'D_Acc分布 (均值{accel_df["D_Acc(加速距离m)"].mean():.1f}m)', fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.3)
    fig.suptitle(f'匝道车加速度指标 - {seg_name}', fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ── 指标4：可接受间隙（GLD/GLG/GTL）─────────────────

def compute_accepted_gaps(df, lane_ramp=5, lane_target=4, y_tol=8.0, t_window=0.5):
    """计算每辆匝道车汇入时的可接受间隙。
    算法：
      1. 找每辆匝道车(lane_ramp)的汇入点：LaneID 第一次从 lane_ramp→lane_target 的帧
      2. 在 t_merge±t_window 内，找 lane_target 且 |y-y_merge|<y_tol 的同车道车
      3. 按x找前车(x<x_merge,前方最近)和后车(x>x_merge,后方最近)
      4. GLD=前车距离, GLG=后车距离, GTL=GLD+GLG
    返回 DataFrame，每行一辆汇入车。
    """
    if 'LaneID' not in df.columns:
        return pd.DataFrame()
    # 找所有匝道车
    ramp_vids = df[df['LaneID'] == lane_ramp]['VehicleID'].unique()
    rows = []
    for vid in ramp_vids:
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        lanes = g['LaneID'].values
        # 找第一次 ramp→target 的切换
        merge_idx = None
        for i in range(1, len(lanes)):
            if lanes[i - 1] == lane_ramp and lanes[i] == lane_target:
                merge_idx = i; break
        if merge_idx is None:
            continue   # 未汇入，跳过
        t_merge = float(g.iloc[merge_idx]['Time(s)'])
        x_merge = float(g.iloc[merge_idx]['x-axis position(m)'])
        y_merge = float(g.iloc[merge_idx]['y-axis position(m)'])
        # 在 t_merge±t_window 找同车道(lane_target)车
        near = df[(df['Time(s)'].between(t_merge - t_window, t_merge + t_window)) &
                  (df['LaneID'] == lane_target) &
                  (df['VehicleID'] != vid)].copy()
        if near.empty:
            rows.append({'VehicleID': int(vid), 't_merge': t_merge,
                         'x_merge': x_merge, 'front_vid': None, 'rear_vid': None,
                         'GLD': None, 'GLG': None, 'GTL': None, 'note': '无同车道车'})
            continue
        # 每辆车取最接近 t_merge 的一帧（同步快照）
        near['dt'] = (near['Time(s)'] - t_merge).abs()
        snap = near.sort_values('dt').drop_duplicates('VehicleID')
        # y 双条件：排除 |y-y_merge|>y_tol 的（邻车道）
        snap = snap[(snap['y-axis position(m)'] - y_merge).abs() < y_tol]
        if snap.empty:
            rows.append({'VehicleID': int(vid), 't_merge': t_merge,
                         'x_merge': x_merge, 'front_vid': None, 'rear_vid': None,
                         'GLD': None, 'GLG': None, 'GTL': None, 'note': '同y范围无车'})
            continue
        snap = snap.sort_values('x-axis position(m)')
        # 车辆 x 递减行驶：前方车 x 更小
        front = snap[snap['x-axis position(m)'] < x_merge]
        rear = snap[snap['x-axis position(m)'] > x_merge]
        front_vid = None
        rear_vid = None
        front_dist = None
        rear_dist = None
        if not front.empty:
            f = front.iloc[-1]   # 前方最近（x最大的那辆）
            front_vid = int(f['VehicleID'])
            front_dist = x_merge - float(f['x-axis position(m)'])
        if not rear.empty:
            r = rear.iloc[0]     # 后方最近（x最小的那辆）
            rear_vid = int(r['VehicleID'])
            rear_dist = float(r['x-axis position(m)']) - x_merge
        gld = front_dist
        glg = rear_dist
        gtl = (gld + glg) if (gld is not None and glg is not None) else None
        # 车头时距：前/后车穿过汇入点x的时刻与匝道车的时刻之差
        # 超过6秒的前/后车不统计
        h_front = None
        h_rear = None
        GAP_TIME_LIMIT = 6.0   # 时间间隙上限（秒）
        if front_vid is not None:
            fg = df[df['VehicleID'] == front_vid].sort_values('Time(s)')
            fx = fg['x-axis position(m)'].values
            ft = fg['Time(s)'].values
            if x_merge >= fx.min() and x_merge <= fx.max():
                t_front = float(np.interp(x_merge, fx[::-1], ft[::-1]))
                h_front_val = abs(t_front - t_merge)
                if h_front_val <= GAP_TIME_LIMIT:
                    h_front = round(h_front_val, 2)
                else:
                    front_vid = None   # 超过6秒，不统计
        if rear_vid is not None:
            rg = df[df['VehicleID'] == rear_vid].sort_values('Time(s)')
            rx = rg['x-axis position(m)'].values
            rt = rg['Time(s)'].values
            if x_merge >= rx.min() and x_merge <= rx.max():
                t_rear = float(np.interp(x_merge, rx[::-1], rt[::-1]))
                h_rear_val = abs(t_rear - t_merge)
                if h_rear_val <= GAP_TIME_LIMIT:
                    h_rear = round(h_rear_val, 2)
                else:
                    rear_vid = None   # 超过6秒，不统计
        note = ''
        if gld is None: note += '无前车 '
        if glg is None: note += '无后车'
        rows.append({'VehicleID': int(vid), 't_merge': t_merge,
                     'x_merge': round(x_merge, 1),
                     'front_vid': front_vid, 'rear_vid': rear_vid,
                     'GLD': round(gld, 2) if gld is not None else None,
                     'GLG': round(glg, 2) if glg is not None else None,
                     'GTL': round(gtl, 2) if gtl is not None else None,
                     'h_front(前车时距s)': round(h_front, 2) if h_front is not None else None,
                     'h_rear(后车时距s)': round(h_rear, 2) if h_rear is not None else None,
                     'note': note.strip()})
    return pd.DataFrame(rows)


def plot_gap_dist(gap_df, seg_name, out_path):
    """画 GLD/GLG/GTL 三联图（频次+累积频率，仿论文 Fig.3）"""
    valid = gap_df.dropna(subset=['GTL'])
    if valid.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, col, title in zip(axes, ['GLD', 'GLG', 'GTL'],
                              ['前间隙 GLD', '后间隙 GLG', '总间隙 GTL']):
        data = gap_df[col].dropna()
        if data.empty:
            ax.set_title(f'{title}（无数据）'); continue
        bins = np.arange(0, min(20, float(data.max()) + 1) + 0.5, 0.5)
        counts, edges = np.histogram(data, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        # 频次柱状图
        ax.bar(centers, counts, width=0.4, color='#4CAF50', alpha=0.7, label='频次')
        # 累积频率曲线
        cum = np.cumsum(counts) / counts.sum() * 100
        ax2 = ax.twinx()
        ax2.plot(centers, cum, color='#d62728', marker='o', linewidth=2, label='累积%')
        ax2.set_ylim(0, 105)
        ax2.set_ylabel('累积频率 (%)', color='#d62728', fontsize=11)
        ax2.tick_params(axis='y', labelcolor='#d62728')
        ax.set_xlabel(f'{title} (米)', fontsize=12)
        ax.set_ylabel('频次', fontsize=12)
        ax.set_title(f'{title}\n中位{data.median():.1f}m (n={len(data)})', fontsize=13)
        ax.grid(True, linestyle='--', alpha=0.3)
        # 6m 阈值线（对应论文 6s 假设，距离版）
        ax.axvline(6, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    fig.suptitle(f'可接受间隙分布 - {seg_name}', fontsize=15, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def gap_stats(gap_df):
    """统计 GLD/GLG/GTL"""
    rows = []
    for col, name in [('GLD', '前间隙GLD'), ('GLG', '后间隙GLG'), ('GTL', '总间隙GTL')]:
        data = gap_df[col].dropna()
        if data.empty:
            continue
        rows.append({
            '指标': name,
            '样本数': len(data),
            '均值': round(data.mean(), 2),
            '中位数': round(data.median(), 2),
            '最小值': round(data.min(), 2),
            '最大值': round(data.max(), 2),
            '≤3m占比': f'{(data <= 3).mean() * 100:.1f}%',
            '≤6m占比': f'{(data <= 6).mean() * 100:.1f}%',
        })
    return pd.DataFrame(rows)


# ── 主流程 ────────────────────────────────────────────

def main():
    root = tk.Tk()
    root.withdraw()
    print("═" * 60)
    print("  断面穿越分析工具")
    print("  车头时距 / 车头间距 / 加速度指标")
    print("═" * 60)

    accel_dir = filedialog.askdirectory(
        title="选择加速度结果文件夹",
        initialdir=os.path.dirname(os.path.abspath(__file__)))
    if not accel_dir:
        print("未选择文件夹，退出。"); return
    json_path = filedialog.askopenfilename(
        title="选择分段 JSON（含断面 cross_sections，可取消跳过断面分析）",
        filetypes=[("JSON 文件", "*.json")])
    if not json_path:
        json_path = None
    out_dir = filedialog.askdirectory(title="选择输出目录")
    if not out_dir:
        print("未选择输出目录，退出。"); return
    out_dir = os.path.join(out_dir, '断面分析结果')
    os.makedirs(out_dir, exist_ok=True)
    root.destroy()

    datasets = load_datasets(accel_dir)
    if not datasets:
        print("未找到 *_with_accel.csv"); return
    print(f"\n加载 {len(datasets)} 个片段: {', '.join(datasets.keys())}")

    cross_sections = load_cross_sections(json_path)
    seg_xranges = load_segments_xrange(json_path)
    if cross_sections:
        print(f"断面: {', '.join(n for n, _ in cross_sections)} ({len(cross_sections)}条)")
    else:
        print("无断面（车头时距/间距分析将跳过）")
    if seg_xranges:
        print(f"分段: {', '.join(seg_xranges.keys())}")

    all_headway, all_spacing, all_accel = [], [], []

    for seg_name, df in datasets.items():
        print(f"\n处理片段: {seg_name} ({df['VehicleID'].nunique()}辆车)")
        need = ['x-axis position(m)', 'Time(s)', 'VehicleID']
        if not all(c in df.columns for c in need):
            print(f"  ⚠ 缺少必要列，跳过"); continue

        for cs_name, x_section in cross_sections:
            print(f"  断面 [{cs_name}] x={x_section:.1f}m:")
            cross_df = extract_crossings(df, x_section)
            print(f"    穿越车辆: {len(cross_df)}")
            if not cross_df.empty:
                hw = compute_headway(cross_df)
                if not hw.empty:
                    all_headway.append(hw.assign(断面=cs_name, 片段=seg_name))
                    st = headway_stats(hw, cs_name)
                    for _, r in st.iterrows():
                        print(f"    车头时距 {r['车道']}: 中位{r['中位数']}s FF占比{r['FF占比(h≥3s)']}")
                    plot_headway_dist(hw, cs_name,
                                      os.path.join(out_dir, f'车头时距分布_{seg_name}_{cs_name}.png'))
                sp = compute_spacing(df, x_section)
                if not sp.empty:
                    all_spacing.append(sp.assign(断面=cs_name, 片段=seg_name))
                    plot_spacing_dist(sp, cs_name,
                                      os.path.join(out_dir, f'车头间距分布_{seg_name}_{cs_name}.png'))

        for sname, (x_min, x_max) in seg_xranges.items():
            am = compute_accel_metrics(df, sname, x_min, x_max)
            if not am.empty:
                all_accel.append(am.assign(片段=seg_name))
                print(f"  [{sname}] x=[{x_min:.0f},{x_max:.0f}]m: {len(am)}辆匝道车 "
                      f"A_O均值{am['A_O(平均加速度)'].mean():.2f} D_Acc均值{am['D_Acc(加速距离m)'].mean():.1f}m "
                      f"汇入速度均值{am['汇入速度(km/h)'].mean():.1f}km/h")
                plot_accel_scatter(am, sname,
                                   os.path.join(out_dir, f'加速度散点_{seg_name}_{sname}.png'))

        # ── 可接受间隙（自动识别汇入点，无需断面）──
        if 'LaneID' in df.columns:
            # 自动检测车道编号方案：匝道=最大LaneID，目标=次大
            lanes_sorted = sorted(df['LaneID'].dropna().unique())
            if len(lanes_sorted) >= 2:
                lane_ramp_auto = int(lanes_sorted[-1])      # 最大（匝道）
                lane_target_auto = int(lanes_sorted[-2])    # 次大（汇入目标）
            else:
                lane_ramp_auto, lane_target_auto = 5, 4
            ramp_count = (df['LaneID'] == lane_ramp_auto).sum()
            if ramp_count > 0:
                print(f"  可接受间隙（匝道LaneID={lane_ramp_auto}→{lane_target_auto}, 匝道车{df[df['LaneID']==lane_ramp_auto]['VehicleID'].nunique()}辆）")
            gap = compute_accepted_gaps(df, lane_ramp=lane_ramp_auto, lane_target=lane_target_auto)
            if not gap.empty:
                valid = gap.dropna(subset=['GTL'])
                print(f"  可接受间隙: {len(gap)}个汇入事件，{len(valid)}个有效")
                if len(valid) > 0:
                    print(f"    GLD中位{valid['GLD'].median():.1f}m "
                          f"GLG中位{valid['GLG'].median():.1f}m "
                          f"GTL中位{valid['GTL'].median():.1f}m "
                          f"GTL≤6m占比{(valid['GTL']<=6).mean()*100:.0f}%")
                gap.to_csv(os.path.join(out_dir, f'可接受间隙_{seg_name}.csv'),
                           index=False, encoding='utf-8-sig')
                st = gap_stats(gap)
                if not st.empty:
                    st.to_csv(os.path.join(out_dir, f'可接受间隙统计_{seg_name}.csv'),
                              index=False, encoding='utf-8-sig')
                plot_gap_dist(gap, seg_name,
                              os.path.join(out_dir, f'可接受间隙分布_{seg_name}.png'))

    if all_headway:
        hw_all = pd.concat(all_headway, ignore_index=True)
        hw_all.to_csv(os.path.join(out_dir, '车头时距明细.csv'), index=False, encoding='utf-8-sig')
        stats_list = []
        for (frag, cs), g in hw_all.groupby(['片段', '断面']):
            st = headway_stats(g, cs)
            st.insert(0, '片段', frag)
            stats_list.append(st)
        if stats_list:
            pd.concat(stats_list, ignore_index=True).to_csv(
                os.path.join(out_dir, '车头时距统计.csv'), index=False, encoding='utf-8-sig')
    if all_spacing:
        pd.concat(all_spacing, ignore_index=True).to_csv(
            os.path.join(out_dir, '车头间距明细.csv'), index=False, encoding='utf-8-sig')
    if all_accel:
        pd.concat(all_accel, ignore_index=True).to_csv(
            os.path.join(out_dir, '加速度指标.csv'), index=False, encoding='utf-8-sig')

    print(f"\n{'═' * 60}")
    print(f"  完成！输出目录: {out_dir}")
    files = os.listdir(out_dir)
    print(f"  共 {len(files)} 个文件:")
    for f in files:
        print(f"    {f}")
    print(f"{'═' * 60}")


if __name__ == '__main__':
    main()
