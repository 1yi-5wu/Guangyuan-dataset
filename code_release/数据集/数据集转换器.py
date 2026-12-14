# -*- coding: utf-8 -*-
"""
三个外部数据集 → 统一标准格式转换器
------------------------------------
输出列（与填表.py 兼容）：
  VehicleID, Time(s), LaneID, x-axis position(m), y-axis position(m),
  speed_smooth(km/h), acceleration(m/s²), 数据集

源数据：
  1. location5（重庆大学）: 5_trajectory_lane5-8.csv
     X/Y=米, Velocity=km/h, Acceleration=km/h/s(需/3.6), LaneID 5-8
  2. RML（东南大学）: frenet.csv
     lon=纵向米, lat=横向米, speed=km/h, accel=m/s², laneID 1-5
  3. YTDJ（东南大学）: frenet.csv
     同 RML 格式
"""
import os
import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '标准数据')
os.makedirs(OUT_DIR, exist_ok=True)

ACC_LIMIT = 4.0   # 加速度限幅 m/s²


def conv_location5():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '重庆大学数据集location5/5_trajectory_lane5-8.csv')
    df = pd.read_csv(src, low_memory=False)
    out = pd.DataFrame({
        'VehicleID': df['ID'].astype(int),
        'Time(s)': df['time'],
        'LaneID': df['LaneID'].astype(int),
        'x-axis position(m)': df['X'],
        'y-axis position(m)': df['Y'],
        'speed_smooth(km/h)': df['Velocity'],
        'acceleration(m/s²)': df['Acceleration'] / 3.6,   # km/h/s → m/s²
    })
    out['acceleration(m/s²)'] = out['acceleration(m/s²)'].clip(-ACC_LIMIT, ACC_LIMIT)
    out['数据集'] = 'location5'
    return out


def conv_frenet(src, name):
    df = pd.read_csv(src, low_memory=False)
    out = pd.DataFrame({
        'VehicleID': df['vehicleID'].astype(int),
        'Time(s)': df['time(s)'],
        'LaneID': df['laneID'].astype(int),
        'x-axis position(m)': df['longitudinalDistance(m)'],
        'y-axis position(m)': df['lateralDistance(m)'],
        'speed_smooth(km/h)': df['speed(km/h)'],
        'acceleration(m/s²)': df['acceleration(m/s^2)'],
    })
    out['acceleration(m/s²)'] = out['acceleration(m/s²)'].clip(-ACC_LIMIT, ACC_LIMIT)
    out['数据集'] = name
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    specs = [
        ('location5', conv_location5()),
        ('RML', conv_frenet(os.path.join(here, '东南大学/RML/RML-7/frenet.csv'), 'RML')),
        ('YTDJ', conv_frenet(os.path.join(here, '东南大学/YTDJ/YTDJ-3/frenet.csv'), 'YTDJ')),
    ]
    for name, df in specs:
        path = os.path.join(OUT_DIR, f'{name}_标准.csv')
        df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f'✓ {name}: {len(df)}行, {df["VehicleID"].nunique()}辆车 → {path}')


if __name__ == '__main__':
    main()