# -*- coding: utf-8 -*-
"""
汇入耗时统计
--------------------------------
统计每辆匝道车从「加速段起点」到「汇入主线」的耗时：
  T_merge = t(汇入点) - t(加速段起点)

汇入点：匝道车 LaneID 从 匝道(最大) 切换到 主线目标(次大) 的帧
加速段起点：分段JSON中「加速段」的 x_max（车辆从高x向低x行驶，先经过加速段起点）

输出：
  1. 控制台：按 地点×状态 分组统计（n/均值/P50/P85/范围）
  2. 汇入耗时散点图.png：按 地点×状态 分组的散点+均值线，标注 P50/P85
  3. 汇入耗时统计.csv：每辆车明细
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE, '..')

# 与填表.py 一致的数据集配置
CONFIG = [
    # (key, folder, file_prefix, 默认状态)
    ('DJI_0758', '广园自由流数据（服务等级AB）', 'DJI_0758', '自由流'),
    ('DJI_0756', '广园自由流数据（服务等级AB）', 'DJI_0756', '自由流'),
    ('DJI_0744', '广园拥堵数据', 'DJI_0744', '拥堵流'),
    ('DJI_0788', '广园拥堵数据', 'DJI_0788', '拥堵流'),
    ('DJI_0747_DE', '广园饱和流数据（服务等级DE）/0747', 'DJI_0747', '饱和流'),
    ('DJI_0748_DE', '广园饱和流数据（服务等级DE）/0748', 'DJI_0748', '饱和流'),
    ('DJI_0749_DE', '广园饱和流数据（服务等级DE）/0749', 'DJI_0749', '饱和流'),
    ('DJI_0783_DE', '广园饱和流数据（服务等级DE）/0783', 'DJI_0783', '饱和流'),
    ('DJI_0784_DE', '广园饱和流数据（服务等级DE）/0784', 'DJI_0784', '饱和流'),
    ('DJI_0813_DE', '广园饱和流数据（服务等级DE）/0813', 'DJI_0813', '饱和流'),
    ('龙潭1435', '张凯的数据（上）/1435', None, '自由流'),
    ('龙潭1443', '张凯的数据（上）/1443', None, '自由流'),
    ('龙潭1448', '张凯的数据（上）/1448', None, '自由流'),
]

# 交通状态自动判据阈值（同填表.py）
def classify_state(mainline_speed):
    if mainline_speed is None or pd.isna(mainline_speed):
        return None
    if mainline_speed < 23: return '拥堵流'
    if mainline_speed < 50: return '饱和流'
    return '自由流'


def get_site(key):
    return '龙潭' if '龙潭' in key else '广园'


def main():
    rows = []
    for key, folder, prefix, default_state in CONFIG:
        full = os.path.join(DATA_ROOT, folder)
        # 分段JSON
        jsons = sorted(glob.glob(os.path.join(full, '**',
                       f'{prefix}*分段*.json' if prefix else '*分段*.json'), recursive=True))
        if not jsons:
            print(f'  ⚠ {key}: 无分段JSON，跳过'); continue
        segs = json.load(open(jsons[0], encoding='utf-8')).get('segments', [])
        acc_xrange = None
        for s in segs:
            if '加速' in s.get('name', ''):
                xs = [v[0] for v in s.get('vertices_m', [])]
                if xs:
                    acc_xrange = (min(xs), max(xs))
        if acc_xrange is None:
            print(f'  ⚠ {key}: 无加速段，跳过'); continue
        acc_xmin, acc_xmax = acc_xrange

        # 加速度文件
        accels = sorted(glob.glob(os.path.join(full, '**',
                        f'{prefix}*_with_accel.csv' if prefix else '*_with_accel.csv'), recursive=True))
        if not accels:
            print(f'  ⚠ {key}: 无加速度文件，跳过'); continue
        df = pd.read_csv(accels[0], encoding='utf-8-sig')
        if 'LaneID' not in df.columns:
            print(f'  ⚠ {key}: 无 LaneID'); continue
        lanes = sorted(df['LaneID'].dropna().unique())
        lr, lt = int(lanes[-1]), int(lanes[-2])
        mainline_lanes = [int(lanes[0]), int(lanes[1])]

        # 所有车辆（不预过滤，否则切换后的帧被排除找不到汇入点）
        for vid, g in df.groupby('VehicleID'):
            g = g.sort_values('Time(s)').reset_index(drop=True)
            if len(g) < 10: continue
            # 只保留经过匝道的车
            if lr not in g['LaneID'].values: continue
            # 找汇入点（LaneID 从 lr → lt）
            lanes_seq = g['LaneID'].values
            merge_idx = None
            for i in range(1, len(lanes_seq)):
                if lanes_seq[i-1] == lr and lanes_seq[i] == lt:
                    merge_idx = i; break
            if merge_idx is None: continue
            t_merge = float(g.iloc[merge_idx]['Time(s)'])

            # 加速段起点时刻（车辆x递减，先经过 acc_xmax）
            x_arr = g['x-axis position(m)'].values
            t_arr = g['Time(s)'].values
            if not (acc_xmax >= x_arr.min() and acc_xmax <= x_arr.max()):
                continue
            t_acc_start = float(np.interp(acc_xmax, x_arr[::-1], t_arr[::-1]))
            dur = t_merge - t_acc_start
            if dur <= 0: continue

            # 主线均速（汇入时刻±1.5s，主线两车道）
            t_m = t_merge
            mask = (df['Time(s)'].between(t_m - 1.5, t_m + 1.5)) & (df['LaneID'].isin(mainline_lanes))
            ml = df[mask]['speed_smooth(km/h)'].dropna()
            ml_speed = float(ml.mean()) if len(ml) > 0 else None
            state = classify_state(ml_speed) or default_state

            rows.append({
                '数据集': key, '地点': get_site(key), '交通状态': state,
                '车辆ID': int(vid),
                '加速段起点t(s)': round(t_acc_start, 2),
                '汇入t(s)': round(t_merge, 2),
                '汇入耗时(s)': round(dur, 2),
            })

    if not rows:
        print('未统计到数据'); return
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, '汇入耗时统计.csv'), index=False, encoding='utf-8-sig')
    print(f'已保存 汇入耗时统计.csv（{len(out)}辆）')
    print()

    # ── 分组统计 ──
    print('=== 汇入耗时（秒）按 地点×状态 ===')
    groups = []
    for (loc, st), g in out.groupby(['地点', '交通状态']):
        s = g['汇入耗时(s)']
        groups.append((loc, st, g))
        print(f'  {loc}{st}(n={len(g)}): 均值={s.mean():.1f}s  P50={s.median():.1f}s  '
              f'P85={s.quantile(0.85):.1f}s  范围[{s.min():.1f},{s.max():.1f}]')
    print()

    # ── 绘图 ──
    sites = [s for s in ['广园', '龙潭'] if s in out['地点'].unique()]
    states = [s for s in ['自由流', '饱和流', '拥堵流'] if s in out['交通状态'].unique()]
    groups = [(loc, st) for loc in sites for st in states
              if ((out['地点'] == loc) & (out['交通状态'] == st)).any()]

    SITE_COLOR = {'广园': '#1f77b4', '龙潭': '#9467bd'}
    STATE_MARKER = {'自由流': 'o', '饱和流': 's', '拥堵流': '^'}
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.8), 6))
    for i, (loc, st) in enumerate(groups):
        g = out[(out['地点'] == loc) & (out['交通状态'] == st)]
        ys = g['汇入耗时(s)'].values
        xs = np.full(len(ys), i) + rng.uniform(-0.18, 0.18, size=len(ys))
        color = SITE_COLOR[loc]; marker = STATE_MARKER[st]
        ax.scatter(xs, ys, s=80, alpha=0.65, c=color, marker=marker,
                   edgecolors='black', linewidth=0.5, zorder=3)
        # 均值
        m = float(np.mean(ys)); p50 = float(np.median(ys)); p85 = float(np.percentile(ys, 85))
        ax.hlines(m, i-0.25, i+0.25, colors=color, linewidth=2.2, zorder=2)
        ax.annotate(f'μ={m:.1f}s\nP50={p50:.1f}s\nP85={p85:.1f}s', (i+0.28, m), fontsize=7.5,
                    color=color, fontweight='bold', va='center')

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f'{loc}\n{st}' for loc, st in groups], fontsize=9)
    ax.set_ylabel('汇入耗时 (s)')
    ax.set_xlabel('地点 × 交通状态')
    ax.set_title(f'加速段起点→汇入主线 耗时（n={len(out)}）')
    lo, hi = out['汇入耗时(s)'].min(), out['汇入耗时(s)'].max()
    pad = (hi - lo) * 0.1
    ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')

    from matplotlib.lines import Line2D
    legend_el = [Line2D([0],[0], marker='o', color='w', markerfacecolor=c,
                         markeredgecolor='black', markersize=10, label=loc)
                 for loc, c in SITE_COLOR.items() if loc in sites]
    legend_el += [Line2D([0],[0], marker=m, color='w', markerfacecolor='gray',
                         markeredgecolor='black', markersize=10, label=st)
                  for st, m in STATE_MARKER.items() if st in states]
    ax.legend(handles=legend_el, loc='best', fontsize=8, ncol=2)
    plt.tight_layout()
    out_png = os.path.join(BASE, '汇入耗时散点图.png')
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'已保存 汇入耗时散点图.png')


if __name__ == '__main__':
    main()
