# -*- coding: utf-8 -*-
"""
提取 LaneID 5-8 的数据（合流区主线+匝道）
运行后弹窗选 xlsx 文件，自动输出 csv 到同目录
"""
import os
import pandas as pd
import tkinter as tk
from tkinter import filedialog

root = tk.Tk(); root.withdraw()
xlsx = filedialog.askopenfilename(
    title='选择轨迹 xlsx 文件',
    filetypes=[('Excel 文件', '*.xlsx'), ('所有文件', '*.*')])
if not xlsx:
    print('未选择文件，退出。'); exit()
root.destroy()

print(f'读取: {os.path.basename(xlsx)} ...')
df1 = pd.read_excel(xlsx, sheet_name='part1')
df2 = pd.read_excel(xlsx, sheet_name='part2')
df = pd.concat([df1, df2], ignore_index=True)
del df1, df2
print(f'  原始: {len(df)} 行, {df["ID"].nunique()} 辆车')

# 只保留 LaneID 5-8
df = df[df['LaneID'].isin([5, 6, 7, 8])]
print(f'  LaneID 5-8: {len(df)} 行, {df["ID"].nunique()} 辆车')
print(f'  LaneID分布: {df["LaneID"].value_counts().sort_index().to_dict()}')

base = os.path.dirname(xlsx)
name = os.path.splitext(os.path.basename(xlsx))[0]
out = os.path.join(base, f'{name}_lane5-8.csv')
df.to_csv(out, index=False, encoding='utf-8-sig')
print(f'\n✓ 已保存: {out}')
