# -*- coding: utf-8 -*-
"""
location5 合流/分流数据分离
--------------------------------
读 5_trajectory.xlsx，按车辆行为分类：
  - 合流：Lane 8(匝道) → Lane 7(主线)，匝道车汇入主线
  - 分流：Lane 7(主线) → Lane 8(匝道)，主线车驶离进入匝道
  - 纯主线：始终在 Lane 5-7（不涉及匝道）
  - 纯匝道：始终在 Lane 8（没汇入也没分流）

输出：
  合流车辆轨迹.csv  — 只有合流车的逐帧轨迹
  分流车辆轨迹.csv  — 只有分流车的逐帧轨迹
  车辆分类汇总.csv  — 每辆车的分类结果
"""
import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(BASE, '5_trajectory.xlsx')

# 主线车道 = 5,6,7；匝道 = 8
MAINLINE_LANES = {5, 6, 7}
RAMP_LANE = 8


def classify_vehicle(g):
    """判断一辆车的行为类型"""
    lanes = set(g['LaneID'].dropna().unique())
    has_ramp = RAMP_LANE in lanes
    has_main = bool(lanes & MAINLINE_LANES)

    if not has_ramp and has_main:
        return '纯主线'
    if has_ramp and not has_main:
        return '纯匝道'
    if not has_ramp and not has_main:
        return '其他车道'

    # 既有匝道又有主线：看换道方向
    g = g.sort_values('time')
    lane_seq = g['LaneID'].values
    for i in range(1, len(lane_seq)):
        if lane_seq[i] != lane_seq[i-1]:
            if lane_seq[i-1] == RAMP_LANE and lane_seq[i] in MAINLINE_LANES:
                return '合流'      # 匝道→主线
            if lane_seq[i-1] in MAINLINE_LANES and lane_seq[i] == RAMP_LANE:
                return '分流'      # 主线→匝道
    return '混合（多次换道）'


def main():
    print('读取 5_trajectory.xlsx ...')
    df1 = pd.read_excel(XLSX, sheet_name='part1')
    df2 = pd.read_excel(XLSX, sheet_name='part2')
    df = pd.concat([df1, df2], ignore_index=True)
    del df1, df2
    print(f'  总行数: {len(df)}, 车辆数: {df["ID"].nunique()}')

    # 分类每辆车
    print('\n分类车辆行为...')
    classifications = []
    for vid, g in df.groupby('ID'):
        cat = classify_vehicle(g)
        g_sorted = g.sort_values('time')
        classifications.append({
            'ID': vid,
            '分类': cat,
            '帧数': len(g),
            '起始Lane': int(g_sorted['LaneID'].iloc[0]),
            '结束Lane': int(g_sorted['LaneID'].iloc[-1]),
            '经过车道': sorted(g['LaneID'].dropna().unique().tolist()),
            '速度均值': round(g['Velocity'].mean(), 1),
        })
    cls_df = pd.DataFrame(classifications)
    print(cls_df['分类'].value_counts().to_string())

    # 导出分类汇总
    cls_df.to_csv(os.path.join(BASE, '车辆分类汇总.csv'), index=False, encoding='utf-8-sig')

    # 导出合流车辆轨迹
    merge_ids = cls_df[cls_df['分类'] == '合流']['ID'].values
    merge_df = df[df['ID'].isin(merge_ids)].sort_values(['ID', 'time'])
    merge_df.to_csv(os.path.join(BASE, '合流车辆轨迹.csv'), index=False, encoding='utf-8-sig')
    print(f'\n合流车辆: {len(merge_ids)} 辆, {len(merge_df)} 行 → 合流车辆轨迹.csv')

    # 导出分流车辆轨迹
    diverge_ids = cls_df[cls_df['分类'] == '分流']['ID'].values
    diverge_df = df[df['ID'].isin(diverge_ids)].sort_values(['ID', 'time'])
    diverge_df.to_csv(os.path.join(BASE, '分流车辆轨迹.csv'), index=False, encoding='utf-8-sig')
    print(f'分流车辆: {len(diverge_ids)} 辆, {len(diverge_df)} 行 → 分流车辆轨迹.csv')

    # 纯主线也导出一份（方便对比）
    main_ids = cls_df[cls_df['分类'] == '纯主线']['ID'].values
    main_df = df[df['ID'].isin(main_ids)].sort_values(['ID', 'time'])
    main_df.to_csv(os.path.join(BASE, '主线车辆轨迹.csv'), index=False, encoding='utf-8-sig')
    print(f'纯主线车辆: {len(main_ids)} 辆, {len(main_df)} 行 → 主线车辆轨迹.csv')

    print(f'\n✓ 完成！文件保存在: {BASE}')


if __name__ == '__main__':
    main()
