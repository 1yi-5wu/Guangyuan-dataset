# -*- coding: utf-8 -*-
"""
导出 TCI 基础数据
--------------------------------
从 各种行车指标_汇总.csv 抽出 TCI 的基础量，供论文表格/附录使用。
输出：TCI基础数据.csv（只含匝道汇入车）

列：数据集 / 地点 / 交通状态 / 车辆ID / L / v0 / vm / v_target / a实测 /
    T_search、T_merge / Dacc_need、Dsearch_need、Dmerge_need、D_total / TCI /
    TG_lead、TG_lag、D_Acc、Pm
说明：TCI 的全部输入与中间量都在表里（T_search = T_merge = 2 s），D_total / L 即可复核 TCI。
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, '各种行车指标_汇总.csv')
OUT = os.path.join(BASE, 'TCI基础数据.csv')

COLS = ['数据集', '地点', '交通状态', '车辆ID', 'L(m)',
        'v0(km/h)', 'vm(km/h)', 'v_target', 'a实测',
        'T_search(s)', 'T_merge(s)',
        'Dacc_need(m)', 'Dsearch_need(m)', 'Dmerge_need(m)', 'D_total(m)', 'TCI',
        'TG_lead(s)', 'TG_lag(s)', 'D_Acc(m)', 'Pm']


def main():
    d = pd.read_csv(SRC)
    d = d[d['角色'] == '匝道汇入车'][COLS].copy()
    d = d.sort_values(['地点', '数据集', '车辆ID']).reset_index(drop=True)
    d.to_csv(OUT, index=False, encoding='utf-8-sig')
    print(f'已保存 {OUT}（{len(d)} 辆匝道汇入车）')
    print(d.groupby('地点')['TCI'].agg(['size', 'mean']).round(3).to_string())


if __name__ == '__main__':
    main()
