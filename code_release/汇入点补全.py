# -*- coding: utf-8 -*-
"""
汇入点补全（针对车道编号在匝道车道模型末端提前切换的数据集）
--------------------------------
背景：东南大学数据集（YTDJ、RML）的车道编号在「匝道车道模型末端」就把它并入了目标车道
（YTDJ：lane9/10 的点到 x≈185 就没有了），因此「LaneID 从匝道切到目标车道」这一帧
早于车辆真正并入主线的时刻，使 YTDJ 的汇入位置系统性偏小、失败段内汇入车辆数虚低。

补全规则：LaneID 切换之后，继续往后找第一帧，满足
  ① 车辆仍在目标车道上；
  ② 其横向坐标 y 与「该目标车道上的通过车流（从未上过匝道的车）在同一 x 处的 y 中位数」
     相差小于 THRESH 米，且连续 NRUN 帧都满足；
把这一帧作为汇入点。找不到的车辆保留 LaneID 切换那一帧（并在 CSV 里标出）。

输出：汇入点补全.csv（数据集 / 车辆ID / 切换x / 补全x / 是否采用）
用法：改下面的 ENABLE 后直接运行；填表.py 与 第四章指标计算.py 会自动读取该 CSV。
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, '汇入点补全.csv')

THRESH = 0.6      # 与目标车道通过车流横向中位数的允许偏差（米）
NRUN = 5          # 需连续满足的帧数
X_STEP = 10.0     # 基准曲线按 x 分箱宽度（米）

# 参与补全的数据集（key → 轨迹 CSV / 匝道车道 / 目标车道 / 取基准的 x 范围）
CASES = {
    'YTDJ': dict(csv='数据集/标准数据/YTDJ_with_accel.csv', ramp=[9, 10], target=8,
                 x_lo=60, x_hi=260),
    'RML':  dict(csv='数据集/标准数据/RML_with_accel.csv', ramp=[4], target=3,
                 x_lo=0, x_hi=225),
}
ENABLE = ['YTDJ']          # 目前只对 YTDJ 生效
# 注：RML 有同样机制但轻得多（匝道车道模型延伸到 L 的 92%，归位判定覆盖率仅约 60%），
#     2026-10-09 经确认不启用，保留其 LaneID 切换口径。


def build_ref(df, ramp, target, x_lo, x_hi):
    """目标车道「通过车流」的横向基准 y_ref(x)：只用从未在匝道出现过的车"""
    rids = set(df[df['LaneID'].isin(ramp)]['VehicleID'].unique())
    base = df[(df['LaneID'] == target) & (~df['VehicleID'].isin(rids))]
    bins = np.arange(x_lo, x_hi + X_STEP, X_STEP)
    ks, vs = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        s = base[(base['x-axis position(m)'] >= a) & (base['x-axis position(m)'] < b)]['y-axis position(m)']
        if len(s) > 200:
            ks.append((a + b) / 2)
            vs.append(float(s.median()))
    return ks, vs


def main():
    rows = []
    for key in CASES:
        c = CASES[key]
        df = pd.read_csv(os.path.join(BASE, c['csv']),
                         usecols=['VehicleID', 'Time(s)', 'LaneID',
                                  'x-axis position(m)', 'y-axis position(m)'],
                         low_memory=False)
        ks, vs = build_ref(df, c['ramp'], c['target'], c['x_lo'], c['x_hi'])

        def yref(x):
            return float(np.interp(x, ks, vs))

        rids = sorted(df[df['LaneID'].isin(c['ramp'])]['VehicleID'].unique())
        n_ok = 0
        for v in rids:
            s = df[df['VehicleID'] == v].sort_values('Time(s)').reset_index(drop=True)
            lanes = s['LaneID'].values
            xs = s['x-axis position(m)'].values
            ys = s['y-axis position(m)'].values
            i0 = None
            for i in range(1, len(lanes)):
                if int(lanes[i - 1]) in c['ramp'] and int(lanes[i]) == c['target']:
                    i0 = i
                    break
            if i0 is None:
                continue
            st = None
            if key in ENABLE:
                for i in range(i0, len(lanes)):
                    if int(lanes[i]) != c['target']:
                        continue
                    if all(int(lanes[j]) == c['target'] and abs(ys[j] - yref(xs[j])) < THRESH
                           for j in range(i, min(i + NRUN, len(lanes)))):
                        st = i
                        break
            use = st is not None
            rows.append({'数据集': key, '车辆ID': int(v),
                         '切换x(m)': round(float(xs[i0]), 2),
                         '补全x(m)': round(float(xs[st]), 2) if use else round(float(xs[i0]), 2),
                         '采用补全': bool(use)})
            n_ok += int(use)
        print(f'{key}: 匝道车 {len(rids)} 辆，其中 {n_ok} 辆找到横向归位帧（其余保留 LaneID 切换帧）')

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding='utf-8-sig')
    print('已保存:', OUT)
    if len(out):
        for key, g in out.groupby('数据集'):
            use = g[g['采用补全']]
            if len(use):
                print(f'  {key}: 补全车辆 {len(use)}，位移中位 {(use["补全x(m)"]-use["切换x(m)"]).median():.1f} m，'
                      f'最大 {(use["补全x(m)"]-use["切换x(m)"]).max():.1f} m')


if __name__ == '__main__':
    main()
