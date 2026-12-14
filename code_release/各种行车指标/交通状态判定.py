# -*- coding: utf-8 -*-
"""
交通状态判定工具
----------------
对任意轨迹 CSV（无需分段JSON、无需加速度列），自动判定每个视频的：
  1. 时段状态表（哪些时段是拥堵/饱和/自由流）
  2. 每辆匝道汇入车的状态明细（VID、汇入时刻、主线均速、判定状态）

判据（与填表.py 一致，可改）：
  主线均速 < 23 km/h  → 拥堵流
  23 ≤ 主线均速 < 50  → 饱和流
  主线均速 ≥ 50       → 自由流

主线均速 = 匝道车汇入时刻 ±1.5s 内，主线最内侧两车道（LaneID 最小的两条）的平均速度
速度用位置梯度法现算（不依赖加速度列）。

用法：
  python 交通状态判定.py
  → 选文件夹（递归找 *_masked_tracked.csv 或 *_with_accel.csv）
  → 输出 时段状态表.csv + 匝道车状态明细.csv + 时段图.png
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
FPS = 29.97

# ── 判据阈值（与填表.py 的 AUTO_STATE_THRESH 一致，可改）──
STATE_THRESH = {
    '拥堵流': (0, 23),
    '饱和流': (23, 50),
    '自由流': (50, 9999),
}
STATE_COLOR = {'拥堵流': '#d62728', '饱和流': '#ff7f0e', '自由流': '#2ca02c'}

# 主线均速计算窗口（秒）
MAINLINE_WINDOW = 1.5


def get_lane_numbers(df):
    """匝道=最大LaneID，目标=次大；主线最内侧两条=最小的两个LaneID"""
    lanes = sorted(df['LaneID'].dropna().unique())
    return int(lanes[-1]), int(lanes[-2]), [int(lanes[0]), int(lanes[1])]


def classify(mainline_speed):
    if mainline_speed is None or pd.isna(mainline_speed):
        return '未知'
    for state, (lo, hi) in STATE_THRESH.items():
        if lo <= mainline_speed < hi:
            return state
    return '未知'


def compute_speed_from_position(g):
    """从位置坐标现算速度（km/h），不依赖加速度列"""
    g = g.sort_values('Time(s)').reset_index(drop=True)
    if len(g) < 2:
        return np.array([]), np.array([])
    x = g['x-axis position(m)'].values.astype(float)
    y = g['y-axis position(m)'].values.astype(float)
    t = g['Time(s)'].values.astype(float)
    dt = np.gradient(t)
    dt = np.where(dt > 1e-6, dt, 1.0 / FPS)
    vx = np.gradient(x) / dt
    vy = np.gradient(y) / dt
    v_ms = np.sqrt(vx ** 2 + vy ** 2)
    # 轻量平滑（5帧）
    if len(v_ms) >= 5:
        kernel = np.ones(5) / 5
        v_ms = np.convolve(v_ms, kernel, mode='same')
    return t, v_ms * 3.6


def find_merge_point(g, lane_ramp, lane_target):
    lanes = g['LaneID'].values
    for i in range(1, len(lanes)):
        if lanes[i - 1] == lane_ramp and lanes[i] == lane_target:
            return i
    return None


def analyze_file(csv_path):
    """分析单个文件：返回 (时段表 DataFrame, 匝道车明细 DataFrame)"""
    fname = os.path.basename(csv_path)
    df = pd.read_csv(csv_path)
    if 'LaneID' not in df.columns or 'x-axis position(m)' not in df.columns:
        return None, None

    lane_ramp, lane_target, mainline_lanes = get_lane_numbers(df)

    # ── 1. 全程主线均速时间序列（每秒采样一次）──
    t_min, t_max = df['Time(s)'].min(), df['Time(s)'].max()
    samples = []
    for t_center in np.arange(t_min, t_max, 1.0):
        mask = (df['Time(s)'].between(t_center - 0.5, t_center + 0.5)) & \
               (df['LaneID'].isin(mainline_lanes))
        sub = df[mask]
        if len(sub) < 3:
            continue
        # 算这些主线车的速度
        speeds = []
        for vid, gg in sub.groupby('VehicleID'):
            _, vs = compute_speed_from_position(gg)
            if len(vs) > 0:
                speeds.append(np.median(vs))
        if speeds:
            samples.append({'time': t_center, 'mainline_speed': np.mean(speeds)})
    if not samples:
        return None, None
    timeline = pd.DataFrame(samples)

    # ── 2. 时段划分：把连续同状态的时段合并 ──
    timeline['state'] = timeline['mainline_speed'].apply(classify)
    segments = []
    cur_state = timeline.iloc[0]['state']
    cur_start = timeline.iloc[0]['time']
    for _, row in timeline.iloc[1:].iterrows():
        if row['state'] != cur_state:
            segments.append({'start_s': cur_start, 'end_s': row['time'],
                             'state': cur_state,
                             'mean_speed': round(float(
                                 timeline[(timeline['time'] >= cur_start) &
                                          (timeline['time'] < row['time'])]['mainline_speed'].mean()), 1)})
            cur_start = row['time']
            cur_state = row['state']
    segments.append({'start_s': cur_start, 'end_s': float(timeline.iloc[-1]['time']),
                     'state': cur_state,
                     'mean_speed': round(float(
                         timeline[timeline['time'] >= cur_start]['mainline_speed'].mean()), 1)})
    seg_df = pd.DataFrame(segments)
    seg_df.insert(0, 'file', fname)
    # 转成 mm:ss 格式
    seg_df['时段'] = seg_df.apply(
        lambda r: f"{int(r['start_s'])//60:02d}:{int(r['start_s'])%60:02d} - "
                  f"{int(r['end_s'])//60:02d}:{int(r['end_s'])%60:02d}", axis=1)
    seg_df['时长(s)'] = (seg_df['end_s'] - seg_df['start_s']).round(0).astype(int)

    # ── 3. 每辆匝道汇入车的明细 ──
    ramp_rows = []
    ramp_vids = sorted(df[df['LaneID'] == lane_ramp]['VehicleID'].unique())
    for vid in ramp_vids:
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        if len(g) < 10:
            continue
        mi = find_merge_point(g, lane_ramp, lane_target)
        if mi is None:
            continue   # 没汇入的匝道车不计
        t_merge = float(g.iloc[mi]['Time(s)'])
        x_merge = float(g.iloc[mi]['x-axis position(m)'])
        # 匝道车自己的汇入速度
        _, vs = compute_speed_from_position(g)
        vm = float(np.interp(t_merge, g['Time(s)'].values, vs)) if len(vs) > 0 else None
        # 主线均速
        mask = (df['Time(s)'].between(t_merge - MAINLINE_WINDOW, t_merge + MAINLINE_WINDOW)) & \
               (df['LaneID'].isin(mainline_lanes))
        sub = df[mask]
        ml_speeds = []
        for _, gg in sub.groupby('VehicleID'):
            _, mvs = compute_speed_from_position(gg)
            if len(mvs) > 0:
                ml_speeds.append(np.median(mvs))
        ml_speed = float(np.mean(ml_speeds)) if ml_speeds else None
        ramp_rows.append({
            'file': fname, 'VehicleID': int(vid),
            '汇入时刻(s)': round(t_merge, 1),
            '汇入时刻': f"{int(t_merge)//60:02d}:{int(t_merge)%60:02d}",
            'vm(km/h)': round(vm, 1) if vm else None,
            '主线均速': round(ml_speed, 1) if ml_speed else None,
            '判定状态': classify(ml_speed),
        })
    ramp_df = pd.DataFrame(ramp_rows)
    return seg_df, ramp_df


def plot_timeline(all_segs, out_path):
    """画每个文件的时段状态时间轴"""
    if not all_segs:
        return
    files = all_segs['file'].unique()
    fig, ax = plt.subplots(figsize=(13, max(3, len(files) * 0.6 + 1)))
    for i, f in enumerate(files):
        sub = all_segs[all_segs['file'] == f]
        for _, r in sub.iterrows():
            color = STATE_COLOR.get(r['state'], '#888')
            ax.barh(i, r['end_s'] - r['start_s'], left=r['start_s'],
                    height=0.6, color=color, edgecolor='white', linewidth=0.5)
            # 标注状态+速度
            mid = (r['start_s'] + r['end_s']) / 2
            if r['end_s'] - r['start_s'] > 10:
                ax.text(mid, i, f"{r['state']}\n{r['mean_speed']:.0f}",
                        ha='center', va='center', fontsize=7, color='white', fontweight='bold')
    ax.set_yticks(range(len(files)))
    ax.set_yticklabels([f[:25] for f in files], fontsize=8)
    ax.set_xlabel('时间 (s)')
    ax.set_title('各视频交通状态时段')
    # 图例
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=s) for s, c in STATE_COLOR.items()]
    ax.legend(handles=handles, loc='upper right', fontsize=9)
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    root = tk.Tk(); root.withdraw()
    print("═" * 60)
    print("  交通状态判定工具")
    print("═" * 60)
    top = filedialog.askdirectory(title="选择顶层目录（递归查找轨迹 CSV）")
    if not top:
        print("未选择目录，退出。"); return
    root.destroy()

    # 递归找 csv（优先 with_accel，没有就 masked_tracked）
    csvs = []
    for dirpath, _, fnames in os.walk(top):
        for fn in fnames:
            if fn.endswith('_with_accel.csv') or fn.endswith('_masked_tracked.csv'):
                csvs.append(os.path.join(dirpath, fn))
    # 同名优先 with_accel
    seen = {}
    for p in csvs:
        key = os.path.basename(p).replace('_with_accel.csv', '').replace('_masked_tracked.csv', '')
        if key not in seen or '_with_accel' in p:
            seen[key] = p
    csvs = sorted(seen.values())

    print(f"\n找到 {len(csvs)} 个文件：")
    for p in csvs:
        print(f"  - {os.path.basename(p)}")

    all_segs, all_ramps = [], []
    for p in csvs:
        print(f"\n分析: {os.path.basename(p)}")
        seg_df, ramp_df = analyze_file(p)
        if seg_df is None:
            print("  ⚠ 跳过（缺必要列）"); continue
        all_segs.append(seg_df)
        all_ramps.append(ramp_df)
        # 打印时段表
        print("  时段状态：")
        for _, r in seg_df.iterrows():
            print(f"    {r['时段']}  {r['state']}  均速{r['mean_speed']:.0f}km/h  ({r['时长(s)']}s)")
        if ramp_df is not None and len(ramp_df) > 0:
            # 按状态统计
            cnt = ramp_df['判定状态'].value_counts()
            print(f"  匝道车: {dict(cnt)}")

    if not all_segs:
        print("\n未分析到有效数据"); return

    seg_all = pd.concat(all_segs, ignore_index=True)
    ramp_all = pd.concat(all_ramps, ignore_index=True)

    # 导出
    seg_path = os.path.join(BASE, '时段状态表.csv')
    ramp_path = os.path.join(BASE, '匝道车状态明细.csv')
    seg_all.to_csv(seg_path, index=False, encoding='utf-8-sig')
    ramp_all.to_csv(ramp_path, index=False, encoding='utf-8-sig')
    print(f"\n✓ 时段状态表: {seg_path}")
    print(f"✓ 匝道车状态明细: {ramp_path}")

    # 时段图
    plot_timeline(seg_all, os.path.join(BASE, '交通状态时段图.png'))
    print(f"✓ 时段图: 交通状态时段图.png")

    # 汇总
    print(f"\n{'═' * 60}")
    print("  汇总：各状态的匝道车数量")
    print(f"{'═' * 60}")
    print(ramp_all['判定状态'].value_counts().to_string())
    sat_vids = ramp_all[ramp_all['判定状态'] == '饱和流']
    if len(sat_vids) > 0:
        print(f"\n★ 饱和流匝道车（共{len(sat_vids)}辆）VID 列表：")
        for f, grp in sat_vids.groupby('file'):
            vids = grp['VehicleID'].tolist()
            print(f"  {f}: {vids}")


if __name__ == '__main__':
    main()
