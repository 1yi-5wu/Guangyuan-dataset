# -*- coding: utf-8 -*-
"""
第四章 驾驶行为指标计算
================================================================
按论文第四章框架，对五个地点（广园/龙潭/兰海高速/location5 别名/RML/YTDJ）
的全部匝道汇入车计算四组指标：

  4.1 间隙搜索行为
      (1) 搜索距离     = |可观测到主线位置 − 开始横移位置|
      (2) 搜索时间     = 开始横移时刻 − 可观测到主线时刻
      (3) 汇入前剩余距离 = L − 搜索距离（开始横移点到加速车道末端的剩余）
      (4) 接受间隙     = 汇入时刻前车/后车间隙，与 2s 对比
  4.2 加速行为
      (1) 进入加速车道速度 v0   (2) 汇入主线速度 vm
      (3) 实际驾驶变化 vm−v0    (4) 速度缺口 v_target−vm
      (5) 加速度：均值 / 最大 / 最小 / 标准差
  4.3 汇入行为
      (1) 汇入位置比例  (2) 汇入剩余距离
      (3) 比例>80% 占比 (4) 剩余<10m 占比
  4.4 驾驶任务压缩指标 TCI

口径（已与作者确认）
----------------------------------------------------------------
* 加速车道起点 = 分段JSON「间隙搜索段」起点（也是「可观测到主线位置」）
* 开始横移：车辆到「匝道车道线」的横向距离开始持续变化，横向速度≥0.10 m/s
  连续 5 帧判定为起点；参考线优先取车道边界文件，缺失时用轨迹中位数估计
* 速度缺口基准 = v_target（该地点/该状态的主线速度 P85；广园拥堵流用拥堵工况数据现算）
* 4.4 同时给出两套 TCI：现行口径(汇总表)与间隙段起点口径，便于对照

输出
----------------------------------------------------------------
  4.1_间隙搜索行为.csv / 4.2_加速行为.csv / 4.3_汇入行为.csv / 4.4_驾驶任务压缩指标.csv
  五地点汇总统计.csv
  第四章指标汇总.xlsx
  图/*.png
"""
import os
import re
import glob
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 绘图样式开关 ──────────────────────────────────────────
# 默认沿用原样式（输出到 图/）；设环境变量 FIG_STYLE=science 改用 SciencePlots
# 期刊风格（衬线字 STIX/Times、内向刻度、四边刻度、细轴线、无图例边框、更细网格），
# 输出到 图_science/，便于与现有图逐张对比，互不覆盖。
FIG_STYLE = os.environ.get('FIG_STYLE', '').strip().lower()
FIG_COLORS = os.environ.get('FIG_COLORS', '').strip().lower()
# 分布图样式开关：violin（默认，风琴图）| box（旧的箱线图 + 原始散点）
FIG_DIST = os.environ.get('FIG_DIST', 'violin').strip().lower()
USE_VIOLIN = FIG_DIST not in ('box', 'boxplot', 'box-scatter', 'box_scatter')
USE_SCIENCE = FIG_STYLE in ('science', 'scienceplots', 'sci')
KEEP_COLORS = FIG_COLORS in ('keep', 'tab10', 'orig')      # 只换排版、保留原配色
if USE_SCIENCE:
    import scienceplots                      # noqa: F401
    plt.style.use(['science', 'no-latex'])   # no-latex：不依赖本机 LaTeX 安装
    # science 样式把 savefig.pad_inches 设为 0，标题/边缘文字会贴到画布边上，留一点白边
    plt.rcParams['savefig.pad_inches'] = 0.04
    if KEEP_COLORS:
        plt.rcParams['axes.prop_cycle'] = plt.cycler(
            'color', [c for c in plt.rcParamsDefault['axes.prop_cycle'].by_key()['color']])
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 字号/柱宽全局缩放：论文里单图按 7 cm、四联图按 14 cm 宽排印
FONT_SCALE = float(os.environ.get('FIG_FONT_SCALE', '2.0'))
BAR_SCALE = float(os.environ.get('FIG_BAR_SCALE', '0.34'))   # 柱宽比例（Pm 那幅图不缩放）
for _k in ('font.size', 'axes.titlesize', 'axes.labelsize', 'xtick.labelsize',
           'ytick.labelsize', 'legend.fontsize'):
    _v = plt.rcParams[_k]
    if isinstance(_v, (int, float)):
        plt.rcParams[_k] = _v * FONT_SCALE


def FS(x):
    """字号缩放（配合 FONT_SCALE）"""
    return round(x * FONT_SCALE, 1)


def pad_to_ratio(path, ratio=7.0 / 6.0):
    """把 PNG 白底补边到指定长宽比（不拉伸内容）。"""
    from PIL import Image as PILImage
    im = PILImage.open(path).convert('RGB')
    w, h = im.size
    if abs(w / h - ratio) < 0.005:
        return
    if w / h < ratio:
        nw = round(h * ratio)
        canvas = PILImage.new('RGB', (nw, h), 'white')
        canvas.paste(im, ((nw - w) // 2, 0))
    else:
        nh = round(w / ratio)
        canvas = PILImage.new('RGB', (w, nh), 'white')
        canvas.paste(im, (0, (nh - h) // 2))
    canvas.save(path)


def decorate_combined(fig, axes, labels, label_y=None, hspace=None, bottom=0.11):
    """合并图统一版式：去掉子图标题里的 4.x(n) 前缀，面板下加 (a)(b)… 标签，
    并在面板之间加浅灰分隔线。标签用 figure 坐标，避免被画布底边裁掉。"""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, MultipleLocator
    axes = list(np.ravel(axes))
    fig.tight_layout(rect=(0, bottom, 1, 1))
    if hspace is not None:
        fig.subplots_adjust(hspace=hspace)
    fig.canvas.draw()
    pos = [ax.get_position() for ax in axes]
    for i, (ax, p) in enumerate(zip(axes, pos)):
        ax.set_title(re.sub(r'^4\.\d\(\d\)\s*', '', ax.get_title()),
                     fontsize=FS(14))
        ax.xaxis.label.set_fontsize(FS(13))
        ax.yaxis.label.set_fontsize(FS(13))
        ax.tick_params(axis='y', labelsize=FS(12))
        if getattr(ax, '_pm_horizontal', False):
            ax.tick_params(axis='x', labelsize=FS(12))
        else:
            # 6 组时两行地点标签会挤在一起：看单个面板实际宽度，
            # 而不是整张图宽度（4.3 虽宽，但三栏每栏并不宽）
            ax_w_in = p.width * fig.get_size_inches()[0]
            ax.tick_params(axis='x',
                           labelsize=FS(9) if (len(ax.get_xticks()) > 4 and ax_w_in < 8)
                           else FS(12))
            if getattr(ax, '_tick_20', False):
                ax.yaxis.set_major_locator(MultipleLocator(20))
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_fontsize(FS(10.5))
        if i < len(labels):
            # 面板标签放到横轴刻度文字下方，避免与两行地点标签重叠
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            tick_ys = [t.get_window_extent(renderer).y0
                       for t in ax.get_xticklabels() if t.get_text().strip()]
            if ax.get_xlabel().strip():
                tick_ys.append(ax.xaxis.label.get_window_extent(renderer).y0)
            y_lab = (fig.transFigure.inverted().transform((0, min(tick_ys)))[1] - 0.015
                     if tick_ys else p.y0 - 0.045)
            y_lab = max(y_lab, 0.005)
            fig.text((p.x0 + p.x1) / 2, y_lab,
                     f'({chr(97 + i)}) {labels[i]}',
                     ha='center', va='top', fontsize=FS(11.5))
    x0, x1 = min(p.x0 for p in pos), max(p.x1 for p in pos)
    y0, y1 = min(p.y0 for p in pos), max(p.y1 for p in pos)
    cols = sorted({round(p.x0, 4) for p in pos})
    rows = sorted({round(p.y0, 4) for p in pos})
    for a, b in zip(cols[:-1], cols[1:]):
        x = (a + b) / 2
        fig.add_artist(Line2D([x, x], [y0 - 0.035, y1], transform=fig.transFigure,
                              color='0.85', lw=0.8, zorder=0))
    for a, b in zip(rows[:-1], rows[1:]):
        y = (a + b) / 2
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                              color='0.85', lw=0.8, zorder=0))

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
_fig_suffix = ('_science' + ('_tab10' if KEEP_COLORS else '')) if USE_SCIENCE else ''
FIG_DIR = os.path.join(BASE, '图' + _fig_suffix)

# ── 检测参数 ──────────────────────────────────────────────
LAT_DEV_THRESH = 0.5    # 相对自身初始偏移的横向偏离阈值 (m)
N_CONSEC = 5            # 需连续满足的帧数
BASE_WIN = 15           # 基准偏移的取样帧数（窗口起点起算）
SPEED_MAX = 130.0       # 速度合理上限 (km/h)，超出视为跟踪错误
T_SEARCH = 2.0          # TCI 间隙搜索时间 (s)（与论文正文「取值为 2s」一致，2026-10-08 由 1.5 改为 2.0）
T_MERGE = 2.0           # TCI 汇入时间 (s)
TG_CAP = 15.0           # 间隙上限 (s)，超过视为无约束并记 NaN
TG_ACCEPT = 2.0         # 可接受间隙阈值 (s)
ACCEL_MIN = 0.2         # TCI 要求的最小实测加速度 (m/s²)
INCLUDE_STATES = ['自由流', '拥堵流']   # 参与汇总与出图的交通状态（饱和流分析用不到，如需恢复把 '饱和流' 加回来）

# 插图上的英文名（论文插图统一用英文标注）
SITE_EN = {'广园': 'Guangyuan', '龙潭': 'Longtan', 'location5': 'Lanhai Expwy',
           'RML': 'RML', 'YTDJ': 'YTDJ'}
STATE_EN = {'自由流': 'Free flow', '饱和流': 'Saturated', '拥堵流': 'Congested'}

# 汇总表里的数据集键名映射（汇总表用的是旧名，本脚本用新名）
STATE_KEY_OLD2NEW = {
    '5-龙潭立交合流区-14.35 (2)': '龙潭1435',
    '5-龙潭立交合流区-14.43': '龙潭1443',
    '5-龙潭立交合流区-14.48': '龙潭1448',
}

# 轨迹比例尺修正：个别数据集的轨迹转换用错了标定（米制坐标整体偏大/偏小），
# 这里按「本视频标定 / 轨迹实际用的比例尺」给出修正系数，读入后对 x/y(m) 与速度统一缩放。
#   龙潭1435：轨迹实际用 0.08765 m/px，而它自己的标定是 0.07039（三个区域均值）。
#   佐证：主线车道宽 52px × 0.07039 = 3.66m（正常），× 0.08765 = 4.56m（过宽）。
#   1443/1448 的轨迹比例尺（0.08674/0.08704）与各自标定接近，无需修正。
TRAJ_SCALE_FIX = {
    '龙潭1435': 0.07039 / 0.08765,
}


CONFIG = [
    ('DJI_0758', '广园自由流数据（服务等级AB）/加速度结果/DJI_0758_with_accel.csv',
     '广园自由流数据（服务等级AB）/DJI_0758_分段.json',
     '../../第一帧图片/0758-0759/0758车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '自由流'),
    ('DJI_0756', '广园自由流数据（服务等级AB）/加速度结果/DJI_0756_with_accel.csv',
     '广园自由流数据（服务等级AB）/DJI_0756_分段.json',
     '../../第一帧图片/0756-0757/0756车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '自由流'),
    ('DJI_0744', '广园拥堵数据/加速度结果/DJI_0744_with_accel.csv',
     '广园拥堵数据/DJI_0744_分段.json',
     '../../第一帧图片/0744-0747/0744车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '拥堵流'),
    ('DJI_0788', '广园拥堵数据/加速度结果/DJI_0788_with_accel.csv',
     '广园拥堵数据/DJI_0788_分段.json',
     '../../第一帧图片/0788/0788车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '拥堵流'),
    ('DJI_0747_DE', '广园饱和流数据（服务等级DE）/0747/加速度结果/DJI_0747_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0747/DJI_0747_分段.json',
     '../../第一帧图片/0744-0747/0744车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '饱和流'),
    ('DJI_0748_DE', '广园饱和流数据（服务等级DE）/0748/加速度结果/DJI_0748_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0748/DJI_0748_分段.json',
     '../../第一帧图片/0748-0749/0748车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '饱和流'),
    ('DJI_0749_DE', '广园饱和流数据（服务等级DE）/0749/加速度结果/DJI_0749_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0749/DJI_0749_分段.json',
     '../../第一帧图片/0748-0749/0748车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '饱和流'),
    ('DJI_0783_DE', '广园饱和流数据（服务等级DE）/0783/加速度结果/DJI_0783_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0783/DJI_0783_分段.json',
     '../../第一帧图片/0783/0783车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '饱和流'),
    ('DJI_0784_DE', '广园饱和流数据（服务等级DE）/0784/加速度结果/DJI_0784_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0784/DJI_0784_分段.json',
     '../../第一帧图片/0784-0785/0784-0785车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '饱和流'),
    ('DJI_0813_DE', '广园饱和流数据（服务等级DE）/0813/加速度结果/DJI_0813_with_accel.csv',
     '广园饱和流数据（服务等级DE）/0813/DJI_0813_分段.json',
     '../../第一帧图片/0810-0818/0810-8180车道边界.csv', 5, 4, None, '广园', 88, [5], 4, '饱和流'),
    ('龙潭1435', '张凯的数据（上）/1435/加速度结果/5-龙潭立交合流区-14.35 (2)_with_accel.csv',
     '张凯的数据（上）/1435/5-龙潭立交合流区-14.35 (2)_分段.json',
     '张凯的数据（上）/1435/1435车道边界.csv', 4, 3, None, '龙潭', 235, [4], 3, '自由流'),
    ('龙潭1443', '张凯的数据（上）/1443/加速度结果/5-龙潭立交合流区-14.43_with_accel.csv',
     '张凯的数据（上）/1443/5-龙潭立交合流区-14.43_分段.json',
     '张凯的数据（上）/1443/1443车道边界.csv', 4, 3, None, '龙潭', 235, [4], 3, '自由流'),
    ('龙潭1448', '张凯的数据（上）/1448/加速度结果/5-龙潭立交合流区-14.48_with_accel.csv',
     '张凯的数据（上）/1448/5-龙潭立交合流区-14.48_分段.json',
     '张凯的数据（上）/1448/龙潭立交1448车道边界.csv', 4, 3, None, '龙潭', 235, [4], 3, '自由流'),
    ('location5', '数据集/标准数据/location5_with_accel.csv',
     '数据集/重庆大学数据集location5/5_ROI_分段.json',
     '数据集/重庆大学数据集location5/兰海高速车道边界.csv', 4, 3, 0.064, 'location5', 295, [8], 7, '自由流'),
    ('RML', '数据集/标准数据/RML_with_accel.csv',
     '数据集/东南大学/RML/blurred map_分段.json',
     None, None, None, None, 'RML', 220, [4], 3, '拥堵流'),
    ('YTDJ', '数据集/标准数据/YTDJ_with_accel.csv',
     '数据集/东南大学/YTDJ/blurred map_分段.json',
     None, None, None, None, 'YTDJ', 190, [9, 10], 8, '拥堵流'),
]

# ── v_target：各地点主线自由流速度的 P85 ─────────────────────────────
# 每次运行按当前轨迹数据现算（含比例尺修正），不再写死常量——早起标定的常量
# 会随数据修正而过期（例：龙潭 67 是「1435 未修正 + 只用 1435/1448 两段」时代的 P85，
# 修正后应为 60.4）。自由流数据不可得的地点（RML/YTDJ 只拍到拥堵流）用它全部主线数据。
V_TARGET_SRC = {
    '广园':      {'lanes': [1, 2, 3, 4], 'keys': ['DJI_0756', 'DJI_0758'],
                  'by_state': {'拥堵流': ['DJI_0744', 'DJI_0788']}},
    '龙潭':      {'lanes': [1, 2, 3],    'keys': ['龙潭1435', '龙潭1443', '龙潭1448']},
    'location5': {'lanes': [5, 6, 7],    'keys': ['location5']},
    'RML':       {'lanes': [1, 2, 3],    'keys': ['RML']},
    'YTDJ':      {'lanes': [6, 7, 8],    'keys': ['YTDJ']},
}
# by_state 说明（2026-10-19 确认）：广园拥堵流不用自由流视频的 81.1，而用拥堵工况视频
# （0744/0788）主线 1-4 车道逐帧速度的 P85 —— 与 RML/YTDJ（天生只有拥堵流数据，
# 其 v_target 本就是自身数据的主线 P85）口径一致。


def _p85_mainline(keys, lanes):
    """若干数据集 CSV 的主线车道逐帧速度 P85（含比例尺修正）"""
    csv_of = {c[0]: c[1] for c in CONFIG}
    vals = []
    for key in keys:
        rel = csv_of.get(key)
        if not rel:
            continue
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, usecols=['LaneID', 'speed_smooth(km/h)'], low_memory=False)
        fix = TRAJ_SCALE_FIX.get(key)
        if fix:
            df['speed_smooth(km/h)'] = df['speed_smooth(km/h)'] * fix
        s = df.loc[df['LaneID'].isin(lanes), 'speed_smooth(km/h)'].dropna()
        s = s[(s > 0) & (s <= SPEED_MAX)]
        if len(s):
            vals.append(s.values)
    return round(float(np.percentile(np.concatenate(vals), 85)), 1) if vals else None


def compute_v_targets():
    """现算各地点的 v_target = 该地点主线车道逐帧速度的 P85（含比例尺修正）"""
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

# 汇入点补全表（可选）：由 汇入点补全.py 生成。
# 个别数据集（YTDJ）的车道编号在匝道车道模型末端就把渐变段并入目标车道，
# 使 LaneID 切换早于车辆真正并入主线的时刻；这里用补全后的汇入点 x 覆盖它。
MERGE_FIX = {}
_fix_csv = os.path.join(ROOT, '汇入点补全.csv')
if os.path.exists(_fix_csv):
    _fx = pd.read_csv(_fix_csv)
    MERGE_FIX = {(str(r['数据集']), int(r['车辆ID'])): float(r['补全x(m)'])
                 for _, r in _fx[_fx['采用补全'].astype(str).str.lower().isin(['true', '1'])].iterrows()}
    print(f'汇入点补全表: {len(MERGE_FIX)} 辆（来自 汇入点补全.csv）')


# ══════════════════════════════════════════════════════════
# 基础工具
# ══════════════════════════════════════════════════════════
def get_seg(seg_info, keyword):
    """按关键字取分段（同名分段取第一个）"""
    for s in seg_info['segments']:
        if keyword in s['name']:
            return s
    return None


def load_segments(json_path):
    with open(json_path, encoding='utf-8') as f:
        return json.load(f)


def pix_scale(df):
    """由轨迹自带的 (pix)/(m) 两列拟合像素→米比例尺；没有 pix 列返回 None"""
    if 'x-axis position(pix)' not in df.columns:
        return None
    xp = df['x-axis position(pix)'].values.astype(float)
    xm = df['x-axis position(m)'].values.astype(float)
    m = np.isfinite(xp) & np.isfinite(xm)
    if m.sum() < 10:
        return None
    k = np.polyfit(xp[m], xm[m], 1)
    return float(k[0])


def densify(px, py, step=0.1):
    """按弧长加密折线（最近点查询用，误差 < step/2）"""
    d = np.hypot(np.diff(px), np.diff(py))
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 1e-9:
        return px, py
    n = max(int(s[-1] / step), 2)
    su = np.linspace(0, s[-1], n)
    return np.interp(su, s, px), np.interp(su, s, py)


def side_polyline(bnd, lane, side, scale):
    """取边界文件里某车道某侧的折线，转成米并按弧长排序"""
    s = bnd[(bnd['Lane Number'] == lane) & (bnd['Side'] == side)]
    if len(s) < 2:
        return None
    s = s.groupby('X', as_index=False)['Y'].mean().sort_values('X')
    px = s['X'].values.astype(float) * scale
    py = s['Y'].values.astype(float) * scale
    # 去重（同一位置重复点会让弧长排序退化）
    keep = np.concatenate([[True], (np.hypot(np.diff(px), np.diff(py)) > 1e-6)])
    return px[keep], py[keep]


def traj_centerline(df_lane, x_col, y_col, bin_w=2.0):
    """无边界文件时：用该车道轨迹的横向中位数估计中心线"""
    x = df_lane[x_col].values.astype(float)
    y = df_lane[y_col].values.astype(float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 50:
        return None
    lo, hi = np.floor(x.min()), np.ceil(x.max())
    bins = np.arange(lo, hi + bin_w, bin_w)
    idx = np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)
    xs, ys = [], []
    for i in range(len(bins) - 1):
        mm = idx == i
        if mm.sum() >= 5:
            xs.append(float(np.median(x[mm])))
            ys.append(float(np.median(y[mm])))
    if len(xs) < 3:
        return None
    o = np.argsort(xs)
    return densify(np.array(xs)[o], np.array(ys)[o])


def build_lane_centerline(bnd, lane, scale):
    """匝道车道中心线 = 左右边界的中点。
    某一侧边界未画到汇入区时，用另一侧 + 半个「最近已知车道宽」直接接上，
    使中心线覆盖整条匝道（含渐变段）。
    """
    left = side_polyline(bnd, lane, 'left', scale)
    right = side_polyline(bnd, lane, 'right', scale)
    if left is None and right is None:
        return None
    if left is None:
        return right
    if right is None:
        return left
    lx, ly = left
    rx, ry = right
    gx = rx.copy() if (rx.max() - rx.min()) >= (lx.max() - lx.min()) else lx.copy()
    lY = np.interp(gx, lx, ly, left=np.nan, right=np.nan)
    rY = np.interp(gx, rx, ry, left=np.nan, right=np.nan)
    w = rY - lY                                   # 有符号宽度
    ok = np.isfinite(w)
    if ok.sum() < 2:
        return None
    w_fill = np.interp(gx, gx[ok], w[ok])         # 宽度向两端外推
    cy = np.where(np.isfinite(lY) & np.isfinite(rY), (lY + rY) / 2.0,
                  np.where(np.isfinite(lY), lY + w_fill / 2.0,
                           rY - w_fill / 2.0))
    o = np.argsort(gx)
    gx, cy = gx[o], cy[o]
    keep = np.concatenate([[True], np.diff(gx) > 1e-6])
    return gx[keep], cy[keep]


def extend_polyline(px, py, x_lo, x_hi, n_tan=12):
    """沿两端切线把中心线延伸到 [x_lo, x_hi]，避免车辆行驶到边界未覆盖区时
    「到中心线的距离」被端点到端点的间距主导（那样测的就不是横向偏移了）。"""
    if len(px) < 3:
        return px, py
    o = np.argsort(px)
    px, py = px[o], py[o]
    xs, ys = list(px), list(py)
    # 左端（小 x 侧）
    if xs[0] > x_lo:
        k = min(n_tan, len(xs) - 1)
        dx, dy = xs[k] - xs[0], ys[k] - ys[0]
        if abs(dx) > 1e-9:
            m = dy / dx
            x_new = np.arange(xs[0] - 1.0, x_lo - 1e-6, -1.0)[::-1]
            if len(x_new):
                ys = list(ys[0] + m * (x_new - xs[0])) + ys
                xs = list(x_new) + xs
    # 右端（大 x 侧）
    if xs[-1] < x_hi:
        k = min(n_tan, len(xs) - 1)
        dx, dy = xs[-1] - xs[-1 - k], ys[-1] - ys[-1 - k]
        if abs(dx) > 1e-9:
            m = dy / dx
            x_new = np.arange(xs[-1] + 1.0, x_hi + 1e-6, 1.0)
            if len(x_new):
                ys = ys + list(ys[-1] + m * (x_new - xs[-1]))
                xs = xs + list(x_new)
    return np.array(xs), np.array(ys)


def pick_reference(bnd, bnd_ramp, ramp_df, x_col, y_col, scale):
    """参考线 = 匝道车道的中心线（左右边界中点）；无边界文件时用轨迹中位数兜底。
    返回 (px, py, 来源说明, x覆盖比例)
    """
    rx = ramp_df[x_col].values
    rx = rx[np.isfinite(rx)]
    x_lo, x_hi = float(rx.min()), float(rx.max())
    if bnd is not None and bnd_ramp is not None:
        cl = build_lane_centerline(bnd, bnd_ramp, scale)
        if cl is not None and len(cl[0]) >= 3:
            cov = max(min(cl[0].max(), x_hi) - max(cl[0].min(), x_lo), 0.0) / max(x_hi - x_lo, 1e-6)
            px, py = extend_polyline(cl[0], cl[1], x_lo, x_hi)
            return px, py, f'匝道车道中心线(lane{bnd_ramp} 左右中点)', cov
    cl = traj_centerline(ramp_df, x_col, y_col)
    if cl is None:
        return None, None, '无可用参考线', 0.0
    return cl[0], cl[1], '匝道轨迹中位数估计', 1.0


def detect_lateral_start(t, dist, valid, thresh=0.5, n_consec=5, base_win=15):
    """位置判据检测「开始横移」：车辆相对匝道车道中心线的横向偏移，
    相对它自己在检测窗口起点的偏移（基准）变化超过 thresh 且连续 n_consec 帧。
    基准取窗口前 base_win 帧的中位数，可抵消参考线的恒定偏置。

    返回 (t_start, idx_start, 偏离量) 或 None
    """
    idx = np.where(valid)[0]
    if len(idx) < base_win + n_consec:
        return None
    i0, i1 = idx[0], idx[-1]
    tt = t[i0:i1 + 1]
    dd = dist[i0:i1 + 1]
    if len(tt) < base_win + n_consec:
        return None
    baseline = float(np.median(dd[:base_win]))
    dev = np.abs(dd - baseline)
    run = 0
    for i, h in enumerate(dev >= thresh):
        run = run + 1 if h else 0
        if run >= n_consec:
            j = i - n_consec + 1
            return float(tt[j]), int(i0 + j), float(dev[j])
    return None


def find_merge_idx(lanes, ramp_lanes, target_lane):
    """汇入点 = 由匝道车道切换到目标车道的那一帧（与既有流程一致）"""
    ramp_set = set(ramp_lanes)
    for i in range(1, len(lanes)):
        if int(lanes[i - 1]) in ramp_set and int(lanes[i]) == target_lane:
            return i
    return None


def seg_json_scale(seg_info):
    """从分段 JSON 的顶点反推它内部用的「像素→米」比例尺。
    标注工具在未加载标定文件时会退回默认值 283/3840=0.0737 m/px，
    导致 JSON 的米制坐标与轨迹的米制坐标不是同一套（广园各套相差约 25%）。
    """
    rs = []
    for s in seg_info.get('segments', []):
        vp = np.asarray(s.get('vertices_pix', []), dtype=float)
        vm = np.asarray(s.get('vertices_m', []), dtype=float)
        if vp.ndim != 2 or vm.ndim != 2 or vp.shape != vm.shape or len(vp) == 0:
            continue
        m = np.abs(vp[:, 0]) > 1
        if m.sum():
            rs += list(vm[m, 0] / vp[m, 0])
    rs = [r for r in rs if np.isfinite(r) and r > 0]
    return float(np.median(rs)) if rs else None


def seg_to_traj_factor(seg_info, df):
    """分段 JSON 的米坐标 → 轨迹米坐标 的换算系数。

    分段 JSON 的米制坐标由标注工具「像素 × 比例尺」生成，与轨迹的米制坐标可能不是
    同一套（工具未加载标定时会退回 fallback 283/3840=0.073698；轨迹转换也可能用错
    标定）。**要分析的是轨迹，所以一律把分段边界换算到轨迹坐标系**，否则两者不可比。

    轨迹没有像素列（Frenet 数据）时无法比对，返回 1.0。
    """
    k_json = seg_json_scale(seg_info)
    k_traj = pix_scale(df)
    if not k_json or not k_traj:
        return 1.0, k_json, k_traj, '无法比对'
    if abs(k_json - k_traj) / k_traj <= 0.02:
        return 1.0, k_json, k_traj, '一致'
    if abs(k_json / (283.0 / 3840) - 1) < 0.005:
        return k_traj / k_json, k_json, k_traj, 'JSON用了fallback'
    return k_traj / k_json, k_json, k_traj, 'JSON与轨迹比例尺不同'


def scene_fail_len(seg_path, key=None):
    """从「场景信息.txt」读取实测的汇入失败段长度（米）。

    格式（正则容错，全/半角、有无冒号、'长'/'长度' 均可）：
        汇入失败段长：42.5m
    搜索范围：分段 JSON 所在目录及其上两级目录下的所有 场景信息.txt。
    找不到返回 (None, None)；找到返回 (长度, 文件路径)。
    """
    pat = re.compile(r'汇入失败段\s*长?度?\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)\s*m', re.I)
    pat_pct = re.compile(r'汇入失败段\s*占比\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)\s*%')
    for f in _scene_candidates(seg_path, key):
        try:
            with open(f, encoding='utf-8', errors='ignore') as fh:
                t = fh.read()
        except OSError:
            continue
        mp = pat_pct.search(t)
        if mp:                      # 直接给了占比，最省事也最不容易歧义
            return float(mp.group(1)), f, 'pct'
        m = pat.search(t)
        if m:
            return float(m.group(1)), f, 'len'
    return None, None, None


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


def _scene_candidates(seg_path, key=None):
    """场景信息.txt 的候选路径：分段JSON同目录 → 一级子目录 → 上一级目录 → 回退表"""
    base = os.path.dirname(os.path.abspath(seg_path))
    cands = glob.glob(os.path.join(base, '场景信息.txt'))
    cands += glob.glob(os.path.join(base, '*', '场景信息.txt'))
    cands += glob.glob(os.path.join(os.path.dirname(base), '场景信息.txt'))
    fb = SCENE_FALLBACK.get(key)
    if fb:
        cands.append(os.path.join(ROOT, fb))
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def scene_L(seg_path, key=None):
    """从「场景信息.txt」读取加速车道长度 L（米）。
    格式（正则容错）：加速车道L长88m / 加速车道长：240m / 加速车道长度 295m
    找不到返回 (None, None)。
    """
    pat = re.compile(r'加速车道\s*L?\s*长?度?\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)\s*m', re.I)
    for f in _scene_candidates(seg_path, key):
        try:
            with open(f, encoding='utf-8', errors='ignore') as fh:
                t = fh.read()
        except OSError:
            continue
        m = pat.search(t)
        if m:
            return float(m.group(1)), f
    return None, None


def interp_t_at_x(t, x, x_target, x_decreasing):
    """按 x 插值时刻（方向自适应）"""
    if x_target is None or len(x) < 2:
        return None
    lo, hi = min(x.min(), x.max()), max(x.min(), x.max())
    if not (lo <= x_target <= hi):
        return None
    if x_decreasing:
        return float(np.interp(x_target, x[::-1], t[::-1]))
    return float(np.interp(x_target, x, t))


def compute_tci(v0_kmh, vm_kmh, v_target_kmh, a_ms2, L):
    vals = [v0_kmh, vm_kmh, v_target_kmh, a_ms2, L]
    if any(v is None or not np.isfinite(v) for v in vals) or L <= 0:
        return {}
    v0, vm, vt = v0_kmh / 3.6, vm_kmh / 3.6, v_target_kmh / 3.6
    a = max(a_ms2, 0.01)
    dacc = (vt ** 2 - v0 ** 2) / (2 * a) if vt > v0 else 0.0
    dsearch = vm * T_SEARCH
    dmerge = vt * T_MERGE
    return {'Dacc_need': round(dacc, 1), 'Dsearch_need': round(dsearch, 1),
            'Dmerge_need': round(dmerge, 1), 'D_total': round(dacc + dsearch + dmerge, 1),
            'TCI': round((dacc + dsearch + dmerge) / L, 3)}


# ══════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════
def load_existing():
    """读汇总表：交通状态 + 现行 TCI 口径"""
    p = os.path.join(ROOT, '各种行车指标', '各种行车指标_汇总.csv')
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p)
    d = d[d['角色'] == '匝道汇入车']
    out = {}
    for _, r in d.iterrows():
        key = STATE_KEY_OLD2NEW.get(r['数据集'], r['数据集'])
        out[(key, int(r['车辆ID']))] = {
            '交通状态': r['交通状态'], 'TCI_现行': r['TCI'],
            'v0_现行': r['v0(km/h)'], 'vm_现行': r['vm(km/h)'],
            'a实测_现行': r['a实测'], 'D_Acc_现行': r['D_Acc(m)'],
            'TG_lead_现行': r['TG_lead(s)'], 'TG_lag_现行': r['TG_lag(s)'],
        }
    return out


def process_dataset(cfg, existing):
    (key, csv_rel, seg_rel, bnd_rel, bnd_ramp, bnd_target, bnd_scale,
     site, L, ramp_lanes, target_lane, default_state) = cfg
    csv_path = os.path.join(ROOT, csv_rel)
    seg_path = os.path.join(ROOT, seg_rel)
    if not os.path.exists(csv_path) or not os.path.exists(seg_path):
        print(f'  ✗ {key}: 轨迹或分段文件缺失'); return None, None
    # L 以「场景信息.txt」为准，找不到才用 CONFIG 里的值
    L_scene, scene_f = scene_L(seg_path, key)
    if L_scene:
        if abs(L_scene - L) > 0.5:
            print(f'  L: 场景信息 {L_scene:g}m（CONFIG 里是 {L:g}m，采用场景信息）')
        L = L_scene

    # 只读需要的列（外部数据集单文件上百万行，全列读入内存占用过大）
    want = ['VehicleID', 'Time(s)', 'LaneID', 'x-axis position(m)', 'y-axis position(m)',
            'speed_smooth(km/h)', 'acceleration(m/s²)', 'x-axis position(pix)',
            'y-axis position(pix)']
    head = pd.read_csv(csv_path, nrows=0, encoding='utf-8-sig').columns
    use = [c for c in want if c in head]
    df = pd.read_csv(csv_path, low_memory=False, encoding='utf-8-sig', usecols=use)
    seg = load_segments(seg_path)
    need = ['VehicleID', 'Time(s)', 'LaneID', 'x-axis position(m)', 'y-axis position(m)',
            'speed_smooth(km/h)']
    miss = [c for c in need if c not in df.columns]
    if miss:
        print(f'  ✗ {key}: 缺列 {miss}'); return None, None
    acc_col = 'acceleration(m/s²)' if 'acceleration(m/s²)' in df.columns else None

    x_col, y_col = 'x-axis position(m)', 'y-axis position(m)'
    # 丢弃坐标非有限的点
    n0 = len(df)
    df = df[np.isfinite(df[x_col]) & np.isfinite(df[y_col]) & np.isfinite(df['Time(s)'])].copy()
    if len(df) < n0:
        print(f'    （丢弃 {n0-len(df)} 个坐标缺失点）')

    # 轨迹比例尺修正（个别数据集轨迹转换用错标定）
    fix = TRAJ_SCALE_FIX.get(key)
    if fix:
        df[x_col] *= fix
        df[y_col] *= fix
        df['speed_smooth(km/h)'] *= fix
        if acc_col:
            df[acc_col] *= fix
        print(f'    （轨迹比例尺修正 ×{fix:.4f}：位置与速度按本视频标定重新缩放）')

    # 匝道车行驶方向：按每辆车首末 x 的符号投票
    ramp_all = df[df['LaneID'].isin(ramp_lanes)]
    if ramp_all.empty:
        print(f'  ✗ {key}: 无匝道车'); return None, None
    dirs = []
    for _, gv in ramp_all.groupby('VehicleID'):
        gv = gv.sort_values('Time(s)')
        if len(gv) >= 20:
            dirs.append(np.sign(gv[x_col].iloc[-1] - gv[x_col].iloc[0]))
    x_decreasing = bool(np.nansum(dirs) < 0)

    # 加速车道起点 = 「加速段」起点（NCHRP 顺序里车道内的第一段，靠近合流鼻端），
    # 换算到轨迹的米坐标
    g = get_seg(seg, '加速')
    if g is None:
        print(f'  ✗ {key}: 无「加速段」'); return None, None
    conv, k_json, k_traj, scale_note = seg_to_traj_factor(seg, df)
    gap_x_raw = float(g['x_max_m']) if x_decreasing else float(g['x_min_m'])
    gap_x = gap_x_raw * conv

    # 汇入失败段占加速车道长度的比例：按分段 JSON 的标注范围算
    # （汇入失败段与加速车道区间的重叠长度 ÷ L）
    # 注：场景信息里若写了「汇入失败段长」也不再采用，改用标注口径
    fail_pct = np.nan
    fail_src = '未使用'
    fail_seg = get_seg(seg, '汇入失败')
    if fail_seg is not None and L and L > 0:
        f_lo = min(fail_seg['x_min_m'], fail_seg['x_max_m']) * conv
        f_hi = max(fail_seg['x_min_m'], fail_seg['x_max_m']) * conv
        lane_lo, lane_hi = sorted([gap_x, gap_x - L if x_decreasing else gap_x + L])
        ov = max(0.0, min(f_hi, lane_hi) - max(f_lo, lane_lo))
        fail_pct = ov / L * 100.0
        fail_src = f'JSON标注（{ov:.1f}m）'

    # 可用长度 = L − 汇入失败段在车道内的长度（Pm 的分母）
    fail_len = fail_pct / 100.0 * L if np.isfinite(fail_pct) else 0.0
    L_usable = max(L - fail_len, 1e-6)
    print(f'    L={L:g}m，汇入失败段 {fail_len:.1f}m，可用长度 {L_usable:.1f}m'
          f'（Pm 以此为分母）')

    # 各任务区段占加速车道长度的比例（4.3(1) 图中自下而上堆叠）
    #   加速段/间隙搜索段/汇流操纵段：取分段 JSON 的 x 跨度（换算后）；汇入失败段：取实测值
    seg_pct = {}
    for _lab, _kw in [('加速段', '加速'), ('间隙搜索段', '间隙'), ('汇流操纵段', '汇流')]:
        _s = get_seg(seg, _kw)
        if _s is not None and L > 0:
            seg_pct[_lab] = abs(_s['x_max_m'] - _s['x_min_m']) * conv / L * 100.0
    seg_pct['汇入失败段'] = fail_pct if np.isfinite(fail_pct) else 0.0
    print('    各区段占 L：' + '，'.join(f'{k} {v:.1f}%' for k, v in seg_pct.items()))

    # 参考车道线
    bnd = None
    if bnd_rel:
        bp = os.path.join(ROOT, bnd_rel)
        if os.path.exists(bp):
            bnd = pd.read_csv(bp)
            if bnd_scale is None:
                bnd_scale = pix_scale(df)
            if bnd_scale is None:
                bnd = None
    ref = pick_reference(bnd, bnd_ramp, ramp_all, x_col, y_col, bnd_scale or 1.0)
    ref_px, ref_py, ref_src, ref_cov = ref
    tree = cKDTree(np.column_stack([ref_px, ref_py])) if ref_px is not None else None

    print(f'  {key}: {len(ramp_all)} 匝道点, 行驶方向 x{"递减" if x_decreasing else "递增"}, '
          f'加速车道起点 x={gap_x:.1f}m'
          + (f'（JSON记{gap_x_raw:.1f}m ×{conv:.3f} 换算, {scale_note}）' if abs(conv - 1) > 1e-9 else '')
          + f', 参考线={ref_src}(覆盖{ref_cov*100:.0f}%)')
    if np.isfinite(fail_pct):
        print(f'    汇入失败段占比 {fail_pct:.1f}%（来源：{fail_src}）')
    if abs(conv - 1) <= 1e-9 and scale_note == 'JSON与轨迹比例尺不同':
        print(f'    ⚠ 比例尺不一致且未换算：JSON {k_json:.5f} vs 轨迹 {k_traj:.5f}，'
              f'相差 {(k_json/k_traj-1)*100:+.0f}%，需人工确认')

    # 目标车道中心线（判断横移方向用）
    tgt = df[df['LaneID'] == target_lane]
    tgt_y_med = float(tgt[y_col].median()) if len(tgt) else np.nan

    rows41, rows42, rows43, rows44 = [], [], [], []
    n_det = 0
    for vid, gv in df.groupby('VehicleID'):
        gv = gv.sort_values('Time(s)').reset_index(drop=True)
        lanes = gv['LaneID'].values
        if len(gv) < 10:
            continue
        i_merge = find_merge_idx(lanes, ramp_lanes, target_lane)
        if i_merge is None:
            continue
        # 汇入点补全（见 汇入点补全.py）：把汇入点后移到「横向归位到目标车道车流」的那一帧
        _fx = MERGE_FIX.get((key, int(gv['VehicleID'].iloc[0])))
        if _fx is not None:
            _xs = gv[x_col].values
            _dd = np.abs(_xs - _fx)
            _j = int(np.argmin(_dd))
            if _j > i_merge and _dd[_j] <= 3.0:
                i_merge = _j
        t_merge = float(gv['Time(s)'].iloc[i_merge])
        x_merge = float(gv[x_col].iloc[i_merge])
        vm = float(gv['speed_smooth(km/h)'].iloc[i_merge])

        # 车辆完整轨迹（匝道段 + 汇入后一小段，用于横向检测）
        t = gv['Time(s)'].values.astype(float)
        x = gv[x_col].values.astype(float)
        y = gv[y_col].values.astype(float)

        # ── 横向检测：相对「匝道车道中心线」的横向偏移，比自身基准偏移超过阈值 ──
        # 检测窗口 = 加速车道起点之后（按行驶方向）到汇入点
        t_start = x_start = None
        lat_dev = np.nan
        base_off = np.nan
        win_started_late = False
        if tree is not None:
            dist, _ = tree.query(np.column_stack([x, y]))
            on_ramp = (gv['LaneID'].isin(ramp_lanes)).values
            beyond = (x <= gap_x + 1e-9) if x_decreasing else (x >= gap_x - 1e-9)
            valid = on_ramp & (t <= t_merge + 1e-9) & beyond & np.isfinite(dist)
            if valid.sum() >= BASE_WIN + N_CONSEC:
                iw = np.where(valid)[0]
                win_started_late = bool(x[iw[0]] > gap_x) if x_decreasing else bool(x[iw[0]] < gap_x)
                base_off = float(np.median(dist[iw[0]:iw[0] + BASE_WIN]))
                hit = detect_lateral_start(t, dist, valid, LAT_DEV_THRESH, N_CONSEC, BASE_WIN)
                if hit:
                    t_start, i_start, lat_dev = hit
                    x_start = float(x[i_start])

        # 4.1 ─────────────────────────────────
        t_gap = interp_t_at_x(t, x, gap_x, x_decreasing)
        if t_start is not None:
            n_det += 1
        search_dist = abs(x_start - gap_x) if x_start is not None else np.nan
        # 搜索时间：从车辆到达加速车道起点起算；轨迹起点已在起点之后时退化为从轨迹起点起算
        t_ref = t_gap
        if t_ref is None and len(t) > 0:
            iw = np.where((gv['LaneID'].isin(ramp_lanes)).values)[0]
            if len(iw):
                t_ref = float(t[iw[0]])
        search_time = (t_start - t_ref) if (t_start is not None and t_ref is not None) else np.nan
        if np.isfinite(search_time):
            search_time = max(search_time, 0.0)
        remain_dist = (L - search_dist) if np.isfinite(search_dist) else np.nan
        # 接受间隙：汇入时刻目标车道上前车/后车的时间间隙
        # 行驶方向 x 递减时「前车」= x 更小；x 递增时「前车」= x 更大
        fwd = 1.0 if x_decreasing else -1.0
        mainline_lanes = [l for l in df['LaneID'].dropna().unique() if int(l) not in set(ramp_lanes)]

        def gap_pair(lane_filter):
            """返回 (TG_lead, TG_lag)：取汇入时刻目标车道上距汇入点最近的前车/后车。
            前车 = 沿行驶方向在汇入点之前（已通过汇入点）；后车 = 尚未到达汇入点。"""
            near_ = df[(df['Time(s)'].between(t_merge - 0.5, t_merge + 0.5)) &
                       (df['LaneID'].isin(lane_filter)) &
                       (df['VehicleID'] != vid)].copy()
            if not len(near_):
                return np.nan, np.nan
            cand_ids = near_['VehicleID'].unique()
            best_lead = (np.inf, np.nan)   # (纵向距离, 间隙)
            best_lag = (np.inf, np.nan)
            for vid2 in cand_ids:
                g2 = df[df['VehicleID'] == vid2].sort_values('Time(s)')
                g2 = g2.sort_values('Time(s)')
                xx, tt2 = g2[x_col].values, g2['Time(s)'].values
                if len(xx) < 3 or not (xx.min() <= x_merge <= xx.max()):
                    continue
                xm = float(np.interp(t_merge, tt2, xx))
                along = (x_merge - xm) * fwd        # >0 前车（已过汇入点）
                tg = interp_t_at_x(tt2, xx, x_merge, x_decreasing)
                if tg is None:
                    continue
                val = abs(tg - t_merge)
                if val > TG_CAP:
                    continue
                d = abs(xm - x_merge)
                if along > 0 and d < best_lead[0]:
                    best_lead = (d, round(val, 2))
                elif along < 0 and d < best_lag[0]:
                    best_lag = (d, round(val, 2))
            return best_lead[1], best_lag[1]

        tg_lead, tg_lag = gap_pair([target_lane])                  # 目标车道内（本脚本主口径）
        tg_lead_w, tg_lag_w = gap_pair(mainline_lanes)             # 全部主线车道（与既有汇总表同口径）

        ex = existing.get((key, int(vid)), {})
        state = ex.get('交通状态', default_state)

        rows41.append({
            '数据集': key, '地点': site, '交通状态': state, '车辆ID': vid, 'L(m)': L,
            '加速车道起点x(m)': round(gap_x, 1),
            '开始横移t(s)': round(t_start, 2) if t_start is not None else None,
            '开始横移x(m)': round(x_start, 1) if x_start is not None else None,
            '搜索距离(m)': round(search_dist, 1) if np.isfinite(search_dist) else None,
            '搜索时间(s)': round(search_time, 2) if np.isfinite(search_time) else None,
            '汇入前剩余距离(m)': round(remain_dist, 1) if np.isfinite(remain_dist) else None,
            '偏离量(m)': round(lat_dev, 2) if np.isfinite(lat_dev) else None,
            '基准偏移(m)': round(base_off, 2) if np.isfinite(base_off) else None,
            '起点不可观测': win_started_late,
            '参考线来源': ref_src,
            '汇入t(s)': round(t_merge, 2), '汇入x(m)': round(x_merge, 1),
            'TG_lead(s)': tg_lead, 'TG_lag(s)': tg_lag,
            'TG_lead≥2s': (None if not np.isfinite(tg_lead) else bool(tg_lead >= TG_ACCEPT)),
            'TG_lag≥2s': (None if not np.isfinite(tg_lag) else bool(tg_lag >= TG_ACCEPT)),
            'TG_lead_全主线(s)': tg_lead_w, 'TG_lag_全主线(s)': tg_lag_w,
        })

        # 4.2 ─────────────────────────────────
        # v0：加速车道起点处的速度
        i_v0 = None
        if x.min() <= gap_x <= x.max():
            t_v0 = interp_t_at_x(t, x, gap_x, x_decreasing)
            if t_v0 is not None:
                i_v0 = int(np.argmin(np.abs(t - t_v0)))
        if i_v0 is None:
            i_v0 = 0
        v0 = float(gv['speed_smooth(km/h)'].values[i_v0])
        if not (0.0 < v0 <= SPEED_MAX):
            v0 = np.nan
        if not (0.0 < vm <= SPEED_MAX):
            vm = np.nan
        v_target = vt_of(site, state)
        # 加速度统计窗口：加速车道起点 → 汇入点
        i_m = int(np.argmin(np.abs(t - t_merge)))
        lo, hi = min(i_v0, i_m), max(i_v0, i_m)
        a_win = np.array([])
        if acc_col and hi > lo:
            a_win = gv[acc_col].values[lo:hi + 1].astype(float)
            a_win = a_win[np.isfinite(a_win)]
        a_mean_abs = round(float(np.mean(np.abs(a_win))), 3) if len(a_win) else None
        a_mean_net = round(abs(float(np.mean(a_win))), 3) if len(a_win) else None
        a_max = round(float(np.max(a_win)), 3) if len(a_win) else None
        a_min = round(float(np.min(a_win)), 3) if len(a_win) else None
        a_std = round(float(np.std(a_win, ddof=1)), 3) if len(a_win) > 1 else None
        gap_speed = (round(v_target - vm, 1) if (v_target is not None and np.isfinite(vm)) else None)
        dv = (round(vm - v0, 1) if (np.isfinite(vm) and np.isfinite(v0)) else None)

        rows42.append({
            '数据集': key, '地点': site, '交通状态': state, '车辆ID': vid, 'L(m)': L,
            '进入加速车道速度v0(km/h)': None if not np.isfinite(v0) else round(v0, 1),
            '汇入主线速度vm(km/h)': None if not np.isfinite(vm) else round(vm, 1),
            '实际驾驶变化vm-v0(km/h)': dv,
            'v_target(km/h)': v_target,
            '速度缺口v_target-vm(km/h)': gap_speed,
            'a均值|a|(m/s²)': a_mean_abs, 'a均值净(m/s²)': a_mean_net,
            'a最大(m/s²)': a_max, 'a最小(m/s²)': a_min, 'a标准差(m/s²)': a_std,
            '加速度样本数': int(len(a_win)),
            'v0_现行口径(km/h)': ex.get('v0_现行'),
            'a实测_现行口径(m/s²)': ex.get('a实测_现行'),
        })

        # 4.3 ─────────────────────────────────
        merge_pos = abs(x_merge - gap_x)             # 汇入位置距加速车道起点
        # Pm 的分母用「可用长度」= L − 汇入失败段长度，即车辆用掉了可用段的多大比例
        merge_ratio = merge_pos / L * 100.0   # 分母为整条加速车道 L（含汇入失败段）
        merge_remain = L - merge_pos
        rows43.append({
            '数据集': key, '地点': site, '交通状态': state, '车辆ID': vid, 'L(m)': L,
            '汇入位置(m)': round(merge_pos, 1),
            '汇入比例(%)': round(merge_ratio, 1),
            '汇入剩余距离(m)': round(merge_remain, 1),
            '比例>80%': bool(merge_ratio > 80),
            '剩余<10m': bool(merge_remain < 10),
            '汇入失败段占比(%)': round(fail_pct, 1) if np.isfinite(fail_pct) else None,
            '加速段占比(%)': round(seg_pct.get('加速段', np.nan), 1) if np.isfinite(seg_pct.get('加速段', np.nan)) else None,
            '间隙搜索段占比(%)': round(seg_pct.get('间隙搜索段', np.nan), 1) if np.isfinite(seg_pct.get('间隙搜索段', np.nan)) else None,
            '汇流操纵段占比(%)': round(seg_pct.get('汇流操纵段', np.nan), 1) if np.isfinite(seg_pct.get('汇流操纵段', np.nan)) else None,
        })

        # 4.4 ─────────────────────────────────
        tci_now = ex.get('TCI_现行')
        tci_new = compute_tci(v0, vm, v_target, a_mean_abs, L) if (a_mean_abs or 0) >= ACCEL_MIN else {}
        # 双车道匝道（兰海 location5、YTDJ）按车道数折减：TCI_eff = TCI_raw / 2。
        # 只折减最终 TCI，Dacc/Dsearch/Dmerge 仍保留单车道需求长度，便于追溯。
        tci_lane_factor = 2.0 if site in ('location5', 'YTDJ') else 1.0
        if tci_new:
            tci_new['TCI_未折减'] = tci_new['TCI']
            if tci_lane_factor != 1.0:
                tci_new['TCI'] = round(tci_new['TCI'] / tci_lane_factor, 3)
        rows44.append({
            '数据集': key, '地点': site, '交通状态': state, '车辆ID': vid, 'L(m)': L,
            '车道折减系数': tci_lane_factor,
            'v0(km/h)': None if not np.isfinite(v0) else round(v0, 1), 'v_target(km/h)': v_target,
            'a实测|a|(m/s²)': a_mean_abs,
            'Dacc_need(m)': tci_new.get('Dacc_need'),
            'Dsearch_need(m)': tci_new.get('Dsearch_need'),
            'Dmerge_need(m)': tci_new.get('Dmerge_need'),
            'D_total(m)': tci_new.get('D_total'),
            'TCI(间隙段起点口径)': tci_new.get('TCI'),
            'TCI_未折减': tci_new.get('TCI_未折减'),
            'TCI(现行汇总表)': tci_now,
            'v0_现行(km/h)': ex.get('v0_现行'),
            'a实测_现行(m/s²)': ex.get('a实测_现行'),
        })

    print(f'    → 横移检出 {n_det}/{len(rows41)} 辆')
    return rows41, rows42, rows43, rows44


def group_keys(df):
    """地点 × 交通状态 的分组顺序（地点按固定顺序，状态按 INCLUDE_STATES 顺序）"""
    site_order = ['广园', '龙潭', 'location5', 'RML', 'YTDJ']
    present = set(zip(df['地点'], df['交通状态'].fillna('未标注')))
    keys = []
    for s in site_order:
        for st in INCLUDE_STATES:
            if (s, st) in present:
                keys.append((s, st))
    for s, st in sorted(present):          # 兜底：顺序表之外的组合
        if (s, st) not in keys:
            keys.append((s, st))
    return keys


def summarize(df41, df42, df43, df44):
    """地点 × 交通状态 × 指标汇总"""
    out = []
    for site, state in group_keys(df41):
        a = df41[(df41['地点'] == site) & (df41['交通状态'] == state)]
        b = df42[(df42['地点'] == site) & (df42['交通状态'] == state)]
        c = df43[(df43['地点'] == site) & (df43['交通状态'] == state)]
        d = df44[(df44['地点'] == site) & (df44['交通状态'] == state)]
        if len(c) == 0:
            continue

        def q(s, p):
            s = pd.to_numeric(s, errors='coerce').dropna()
            return round(float(s.quantile(p)), 2) if len(s) else None

        def mn(s):
            s = pd.to_numeric(s, errors='coerce').dropna()
            return round(float(s.mean()), 2) if len(s) else None

        out.append({
            '地点': site, '交通状态': state, '车辆数': len(c),
            # 4.1
            '4.1 搜索距离均值(m)': mn(a['搜索距离(m)']),
            '4.1 搜索距离P85(m)': q(a['搜索距离(m)'], .85),
            '4.1 搜索时间均值(s)': mn(a['搜索时间(s)']),
            '4.1 搜索时间P85(s)': q(a['搜索时间(s)'], .85),
            '4.1 汇入前剩余距离均值(m)': mn(a['汇入前剩余距离(m)']),
            '4.1 横移检出率(%)': round(a['开始横移t(s)'].notna().mean() * 100, 1),
            '4.1 TG_lead均值(s)': mn(a['TG_lead(s)']),
            '4.1 TG_lag均值(s)': mn(a['TG_lag(s)']),
            '4.1 TG_lead≥2s占比(%)': round(a['TG_lead≥2s'].mean() * 100, 1) if a['TG_lead≥2s'].notna().any() else None,
            '4.1 TG_lag≥2s占比(%)': round(a['TG_lag≥2s'].mean() * 100, 1) if a['TG_lag≥2s'].notna().any() else None,
            # 4.2
            '4.2 v0均值(km/h)': mn(b['进入加速车道速度v0(km/h)']),
            '4.2 vm均值(km/h)': mn(b['汇入主线速度vm(km/h)']),
            '4.2 vm-v0均值(km/h)': mn(b['实际驾驶变化vm-v0(km/h)']),
            '4.2 速度缺口均值(km/h)': mn(b['速度缺口v_target-vm(km/h)']),
            '4.2 a均值|a|(m/s²)': mn(b['a均值|a|(m/s²)']),
            '4.2 a最大均值(m/s²)': mn(b['a最大(m/s²)']),
            '4.2 a标准差均值(m/s²)': mn(b['a标准差(m/s²)']),
            # 4.3
            '4.3 汇入比例均值(%)': mn(c['汇入比例(%)']),
            '4.3 汇入比例P85(%)': q(c['汇入比例(%)'], .85),
            '4.3 比例>80%占比(%)': round(c['比例>80%'].mean() * 100, 1),
            '4.3 剩余<10m占比(%)': round(c['剩余<10m'].mean() * 100, 1),
            '4.3 汇入剩余距离均值(m)': mn(c['汇入剩余距离(m)']),
            # 4.4
            '4.4 TCI均值(现行)': mn(d['TCI(现行汇总表)']),
            '4.4 TCI均值(间隙段起点口径)': mn(d['TCI(间隙段起点口径)']),
        })
    return pd.DataFrame(out)


def make_plots(df41, df42, df43, df44, summ):
    """输出按交通状态分组的图：
      * 2×2 / 1×2 合并图（图_science_tab10/按交通状态/）
      * 论文直接使用的 7×6 单图（图/图_单图_SciencePlots/）
    不再生成五地点/全状态混合图。"""
    os.makedirs(FIG_DIR, exist_ok=True)
    by_state = os.path.join(FIG_DIR, '按交通状态')
    os.makedirs(by_state, exist_ok=True)

    def _fit_pm_xlim(ax):
        """Pm 竖条版式的 x 范围调整；横向堆叠条不需要。"""
        if getattr(ax, '_pm_horizontal', False):
            return
        """Pm 图横向版式：左右各留 1/12 余量，并把柱子整体右移让出左上角图例。

        图例宽度在 tight_layout 之后测量（此时轴宽已定型），按轴宽比例换算成数据坐标，
        保证第一根柱子从图例右缘之外开始；右端保留约 0.15 个单位的余量。
        """
        leg = ax.get_legend()
        if leg is None:
            return
        fig = ax.figure
        fig.canvas.draw()
        frac = leg.get_window_extent().width / max(ax.get_window_extent().width, 1)
        n = len(ax.get_xticks())
        bars_span = (n - 1) + 0.72                     # 柱群总宽（含半根柱）
        span = max(n * 7 / 6.0, (bars_span + 0.30) / max(1 - frac, 0.35))
        left_pad = 0.10 + frac * span                  # 图例宽 + 少量间隙
        x0 = -(0.36 + left_pad)
        ax.set_xlim(x0, x0 + span)
        fig.canvas.draw()

    def draw(keys, labels, summ_sub, out_dir, tag=''):
        def dist(ax, df, col, title, ylabel, legend=True, ylim=None, legend_loc='upper right'):
            """分布图：默认风琴图（核密度 + 白 IQR 箱 + 5~95% 须 + 中位线），
            不画均值线、不标中位数数值、不放图例；FIG_DIST=box 时退回箱线图 + 原始散点。"""
            vals = []
            for (s, st) in keys:
                vals.append(pd.to_numeric(
                    df[(df['地点'] == s) & (df['交通状态'] == st)][col],
                    errors='coerce').dropna().values)
            finite = [v for v in vals if len(v) >= 2]
            for i, v in enumerate(vals):
                if len(v) < 2:
                    continue
                color = f'C{i % 10}'
                if USE_VIOLIN:
                    # 风琴图主体：实测值的核密度
                    vp = ax.violinplot([v], positions=[i], widths=.62,
                                       showmeans=False, showmedians=False,
                                       showextrema=False, bw_method=.25)
                    for body in vp['bodies']:
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(.55)
                        body.set_linewidth(.8)
                    # 白箱体 = IQR；须 = 5~95%；黑实线 = 中位数
                    ax.boxplot([v], positions=[i], widths=.16, whis=(5, 95),
                               patch_artist=True, showfliers=False,
                               manage_ticks=False,
                               boxprops=dict(facecolor='white', edgecolor='black',
                                             linewidth=.8, alpha=.9),
                               whiskerprops=dict(color='black', linewidth=.8),
                               capprops=dict(color='black', linewidth=.8),
                               medianprops=dict(color='k', linewidth=2))
                else:
                    rng = np.random.default_rng(1000 + i)
                    jitter = rng.uniform(-0.18, 0.18, len(v))
                    ax.scatter(np.full(len(v), i) + jitter, v, s=6, color=color,
                               alpha=.45, edgecolors='none', zorder=2)
                    ax.boxplot([v], positions=[i], widths=.5, whis=(5, 95),
                               patch_artist=True, showfliers=False,
                               manage_ticks=False,
                               boxprops=dict(facecolor='white', edgecolor='black',
                                             linewidth=.8, alpha=.55),
                               whiskerprops=dict(color='black', linewidth=.8),
                               capprops=dict(color='black', linewidth=.8),
                               medianprops=dict(color='k', linewidth=2))
                    med = float(np.median(v))
                    ax.text(i + .33, med, f'{med:.1f}', ha='left', va='center',
                            fontsize=FS(7.5), color='k', zorder=5)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(labels, fontsize=FS(8))
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(alpha=.3, axis='y')
            if ylim is not None:
                ax.set_ylim(*ylim)
            elif finite:
                lo = min(float(np.min(v)) for v in finite)
                hi = max(float(np.max(v)) for v in finite)
                pad = (hi - lo) * .06 if hi > lo else 1.0
                ax.set_ylim(lo - pad, hi + pad)
            if legend and not USE_VIOLIN:
                from matplotlib.lines import Line2D
                ax.legend(handles=[Line2D([0], [0], color='k', lw=2,
                                          label='Median')],
                          fontsize=FS(8), loc=legend_loc, framealpha=.9)

        # 4.3(1) 图中自下而上堆叠的任务区段（按 NCHRP 顺序，英文名与论文图注一致）
        SEG_ORDER = [('加速段占比(%)', 'Acceleration', '#8FBF7F'),
                     ('间隙搜索段占比(%)', 'Gap search', '#F2D06B'),
                     ('汇流操纵段占比(%)', 'Merge steering', '#E8A25C'),
                     ('汇入失败段占比(%)', 'Abort', '#D98080')]

        def bar_pm(ax, df):
            """4.3(1) 任务区段占比：横向堆叠条 + 各车 Pm 散点。
            条段顺序与分段拼图一致：Abort → Merge steering → Gap search → Acceleration
            （5 在左、1 在右，横轴 100→0）；自由流地点顺序为广园→兰海→龙潭。
            Pm>100% 的车辆不画点，但仍计入比例统计。"""
            states = {st for _, st in keys}
            pm_keys = list(keys)
            pm_labels = list(labels)
            if states == {'自由流'}:
                site_order = ['广园', 'location5', '龙潭']
                pairs = sorted(
                    zip(pm_keys, pm_labels),
                    key=lambda kv: site_order.index(kv[0][0]) if kv[0][0] in site_order else 99)
                pm_keys = [p[0] for p in pairs]
                pm_labels = [p[1] for p in pairs]
            order = list(SEG_ORDER)[::-1]   # Abort → Merge steering → Gap search → Acceleration
            y = np.arange(len(pm_keys))
            rng = np.random.default_rng(42)
            for i, (s, st) in enumerate(pm_keys):
                sub = df[(df['地点'] == s) & (df['交通状态'] == st)]
                # 与分段拼图一致：5 在左、1 在右，横轴 100→0；
                # 条段从 100 往 0 排，Pm 点才能落在原来的区段里。
                left = 100.0
                for col, lab, color in order:
                    cv = pd.to_numeric(sub[col], errors='coerce').dropna().values
                    if not len(cv):
                        continue
                    h = float(np.mean(cv))
                    left -= h
                    ax.barh(i, h, left=left, height=.72, facecolor=color,
                            alpha=.55, edgecolor='black', linewidth=.8, zorder=1)
                    if h >= 4:
                        cx = left + h / 2
                        lab_disp = lab.replace('Gap search', 'Gap\nsearch').replace(
                            'Merge steering', 'Merge\nsteering')
                        ax.text(cx, i - 0.22, lab_disp, ha='center', va='center',
                                fontsize=FS(7.2), color='#222222', zorder=6,
                                linespacing=0.95)
                        ax.text(cx, i + 0.22, f'{h:.0f}%', ha='center',
                                va='center', fontsize=FS(9), color='#222222',
                                zorder=6)
                # 各车汇入位置 Pm：点收在条的中带，给上下两带的段名/百分比让位
                v = pd.to_numeric(sub['汇入比例(%)'], errors='coerce').dropna().values
                v = v[v <= 100.0]
                if len(v):
                    ax.scatter(v, i + rng.uniform(-.10, .10, len(v)),
                               s=22, facecolor=f'C{i % 10}', alpha=.75,
                               edgecolors='black', linewidths=.4, zorder=4)
            ax.axvline(80, color='r', ls='--', lw=1.5, zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels(pm_labels, fontsize=FS(9))
            ax.invert_yaxis()
            ax.set_xlim(100, 0)
            ax.set_xticks(np.arange(0, 101, 20))
            ax.set_xlabel('Share of acceleration lane length (%)')
            ax.set_title('4.3(1) Task-segment proportions')
            ax.grid(alpha=.3, axis='x')
            ax._pm_axes = True
            ax._pm_horizontal = True
            ax._pm_reverse = True

        def bar_tg(ax, df):
            """4.3(2) 汇入时刻前/后车间隙：左右半琴 split violin。
            每个地点一个 x 位置：左半 TG_lead、右半 TG_lag；黑虚线为 2 s 参考线。"""
            from scipy.stats import gaussian_kde

            pos = np.arange(len(keys))
            width = 0.38
            plot_max = 6.0
            grid = np.linspace(0, plot_max + 0.4, 400)
            lead_vals, lag_vals = [], []
            for s, st in keys:
                sub = df[(df['地点'] == s) & (df['交通状态'] == st)]
                a = pd.to_numeric(sub['TG_lead(s)'], errors='coerce').dropna().values
                b = pd.to_numeric(sub['TG_lag(s)'], errors='coerce').dropna().values
                # 仅影响绘图：>6 s 的间隙不绘入，统计表仍保留全样本
                lead_vals.append(a[a <= plot_max])
                lag_vals.append(b[b <= plot_max])

            def density(v):
                if len(v) < 2:
                    return None
                try:
                    d = gaussian_kde(v, bw_method=.25)(grid)
                except Exception:
                    return None
                m = float(np.max(d))
                return d / m if m > 0 else None

            for i, (v_lead, v_lag) in enumerate(zip(lead_vals, lag_vals)):
                for v, sign, color in [(v_lead, -1, '#4C72B0'),
                                       (v_lag, +1, '#C44E52')]:
                    d = density(v)
                    if d is not None:
                        ax.fill_betweenx(grid, pos[i] + sign * width * d,
                                         np.full_like(grid, pos[i]),
                                         facecolor=color, edgecolor=color,
                                         alpha=.60, linewidth=.8, zorder=2)
                    if len(v) >= 2:
                        bp = ax.boxplot(
                            [v], positions=[pos[i] + sign * .11], widths=.10,
                            capwidths=.04, whis=(5, 95), patch_artist=True,
                            showfliers=False, manage_ticks=False,
                            boxprops=dict(facecolor='white', edgecolor='black',
                                          linewidth=.7, alpha=.9),
                            whiskerprops=dict(color='black', linewidth=.7),
                            capprops=dict(color='black', linewidth=.7),
                            medianprops=dict(color='black', linewidth=1.2))
                        for artist in (bp['boxes'] + bp['whiskers']
                                       + bp['caps'] + bp['medians']):
                            artist.set_zorder(5)

            ax.axhline(2.0, color='k', ls='--', lw=1.5, zorder=3)
            ax.text(0.995, 2.05, '2 s', transform=ax.get_yaxis_transform(),
                    ha='right', va='bottom', fontsize=FS(8), color='k', zorder=6)
            from matplotlib.patches import Patch
            ax.legend([Patch(facecolor='#4C72B0', alpha=.6, edgecolor='#4C72B0'),
                       Patch(facecolor='#C44E52', alpha=.6, edgecolor='#C44E52')],
                      [r'Lead gap $TG_{\mathrm{lead}}$', r'Lag gap $TG_{\mathrm{lag}}$'],
                      fontsize=FS(8), loc='upper right', framealpha=.9)
            ax.set_xlim(-.5, len(keys) - .5)
            ax.set_ylim(0, plot_max + 0.4)
            ax.set_yticks(np.arange(0, plot_max + 0.1, 2))
            ax.set_ylabel('Headway (s)')
            ax.set_xticks(pos)
            ax.set_xticklabels(labels, fontsize=FS(8))
            ax.set_title('4.3(2) Lead / lag headway at merge (vs 2 s)')
            ax.grid(alpha=.3, axis='y')
            ax.set_axisbelow(True)

        def panel44(ax):
            """4.4 驾驶任务压缩指数 TCI（含 TCI=1 参考线）
            量级明显偏小、在主图里被压扁的分组，在其上方空白处补一张放大插图。"""
            dist(ax, df44, 'TCI(间隙段起点口径)', '4.4 Driving task compression index (TCI)',
                 'TCI', legend=True)
            ax.axhline(1.0, color='r', ls='--', lw=1.5)
            ax.text(0.01, 1.0, 'TCI = 1', transform=ax.get_yaxis_transform(),
                    color='r', ha='left', va='bottom', fontsize=FS(9), zorder=6,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.5))

            vals = [pd.to_numeric(df44[(df44['地点'] == s) & (df44['交通状态'] == st)]
                                  ['TCI(间隙段起点口径)'], errors='coerce').dropna().values
                    for s, st in keys]
            y_lo, y_hi = ax.get_ylim()
            x_lo, x_hi = ax.get_xlim()
            H = y_hi - y_lo
            ins_h = 0.30 * H
            for i, v in enumerate(vals):
                if len(v) < 2:
                    continue
                # 拥堵流 TCI 单图：RML 不做放大插图
                if keys[i][0] == 'RML' and tag == '_拥堵流':
                    continue
                if float(np.ptp(v)) > 0.15 * H:        # 没被压扁，不需要插图
                    continue
                cx = i
                # inset_axes 用的是「轴比例」坐标：把组序号换算成比例，插到该组上方空白处
                nf = max(len(keys), 1)
                w_frac = 0.78 / nf
                cx_frac = (cx - x_lo) / (x_hi - x_lo)
                x0_frac = min(max(cx_frac - w_frac / 2, 0.01), 0.99 - w_frac)
                inx = ax.inset_axes([x0_frac, 0.45, w_frac, 0.32])   # 下移一点：避开右上角图例与 TCI=1 参考线
                p05, q1, med, q3, p95 = np.percentile(v, [5, 25, 50, 75, 95])
                if USE_VIOLIN:
                    vp = inx.violinplot([v], positions=[0], widths=.62,
                                        showmeans=False, showmedians=False,
                                        showextrema=False, bw_method=.25)
                    for body in vp['bodies']:
                        body.set_facecolor(f'C{i % 10}')
                        body.set_edgecolor(f'C{i % 10}')
                        body.set_alpha(.55)
                    inx.boxplot([v], positions=[0], widths=.16, whis=(5, 95),
                                patch_artist=True, showfliers=False,
                                manage_ticks=False,
                                boxprops=dict(facecolor='white', edgecolor='black',
                                              linewidth=.8, alpha=.9),
                                whiskerprops=dict(color='black', linewidth=.8),
                                capprops=dict(color='black', linewidth=.8),
                                medianprops=dict(color='k', linewidth=1.8))
                else:
                    rng = np.random.default_rng(2000 + i)
                    jitter = rng.uniform(-0.18, 0.18, len(v))
                    inx.scatter(np.full(len(v), 0) + jitter, v, s=4,
                                color=f'C{i % 10}', alpha=.40, edgecolors='none', zorder=2)
                    inx.boxplot([v], positions=[0], widths=.5, whis=(5, 95),
                                patch_artist=True, showfliers=False, manage_ticks=False,
                                boxprops=dict(facecolor='white', edgecolor='black',
                                              linewidth=.8, alpha=.55),
                                whiskerprops=dict(color='black', linewidth=.8),
                                capprops=dict(color='black', linewidth=.8),
                                medianprops=dict(color='k', linewidth=1.8))
                pad = 0.18 * float(np.ptp(v)) if np.ptp(v) > 0 else 0.05
                inx.set_xlim(-0.62, 0.95); inx.set_ylim(p05 - pad, p95 + pad)
                inx.set_xticks([])
                inx.tick_params(axis='y', labelsize=FS(7))
                inx.set_title(f'{SITE_EN.get(keys[i][0], keys[i][0])} - zoom', fontsize=FS(8), pad=2)
                # 主图上标出被放大的源位置
                ax.add_patch(plt.Rectangle((cx - 0.30, p05), 0.60, max(p95 - p05, 1e-12),
                                           fill=False, ls='--', lw=.9, color='#444444', zorder=5))

        # 每个面板一个 lambda：既用于组合图，也用于单图（论文逐张插图）
        P41 = [('4.1-1_Search_distance',
                lambda ax: dist(ax, df41, '搜索距离(m)', '4.1(1) Search distance',
                                'Search distance (m)', legend=True)),
               ('4.1-2_Search_time',
                lambda ax: dist(ax, df41, '搜索时间(s)', '4.1(2) Search time',
                                'Search time (s)'))]
        # 说明：分布图默认风琴图（不画均值、不标数值、不放图例）；FIG_DIST=box 可退回箱线 + 散点
        # v0 / vm / vm-v0 三个面板统一纵坐标，便于三张图横向对比。
        # 上界 120（速度上限）；下界取 -45 而不是 0：vm-v0 在拥堵流下是负的
        # （YTDJ 中位 -13.9、广园拥堵流 -3.0），按 0 起会把这些箱体裁掉。
        VEL_YLIM = (-45, 120)
        P42 = [('4.2-1_Entry_speed_v0',
                lambda ax: dist(ax, df42, '进入加速车道速度v0(km/h)',
                                '4.2(1) Entry speed $v_0$', r'$v_0$ (km/h)', legend=True,
                                ylim=VEL_YLIM)),
               ('4.2-2_Merge_speed_vm',
                lambda ax: dist(ax, df42, '汇入主线速度vm(km/h)',
                                '4.2(2) Merge speed $v_m$', r'$v_m$ (km/h)', ylim=VEL_YLIM)),
               ('4.2-3_Speed_change_vm_v0',
                lambda ax: dist(ax, df42, '实际驾驶变化vm-v0(km/h)',
                                '4.2(3) Speed change $v_m - v_0$', r'$v_m - v_0$ (km/h)',
                                ylim=VEL_YLIM)),
               ('4.2-4_Speed_gap',
                lambda ax: dist(ax, df42, '速度缺口v_target-vm(km/h)',
                                r'4.2(4) Speed gap $v_{\mathrm{target}} - v_m$',
                                r'$v_{\mathrm{target}} - v_m$ (km/h)'))]
        P43 = [('4.3-1_Pm_and_task_segments', lambda ax: bar_pm(ax, df43)),
               ('4.3-2_Headways', lambda ax: bar_tg(ax, df41))]
        P44 = [('4.4_TCI', panel44)]

        # ① 组合图：搜索距离 + 搜索时间（剩余距离图不再生成）
        fig, axes = plt.subplots(1, 2, figsize=(12 if len(keys) > 2 else 8, 5.8))
        for ax, idx in zip(axes, [0, 1]):
            P41[idx][1](ax)
        decorate_combined(fig, axes,
                          ['Search distance', 'Search time'],
                          bottom=0.13)
        fig.savefig(os.path.join(out_dir, f'4.1_搜索距离与搜索时间{tag}.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(12 if len(keys) > 2 else 9, 9.8))
        for ax, (_, fn) in zip(axes.ravel(), P42):
            fn(ax)
        decorate_combined(fig, axes.ravel(),
                          [r'Entry speed $v_0$', r'Merge speed $v_m$',
                           r'Speed change $v_m - v_0$',
                           r'Speed gap $v_{\mathrm{target}} - v_m$'],
                          hspace=0.42, bottom=0.16)
        fig.savefig(os.path.join(out_dir, f'4.2_加速行为{tag}.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ② 单图：每个面板单独一张（论文按张插图用）
        one_dir = os.path.join(out_dir, '单图')
        os.makedirs(one_dir, exist_ok=True)
        state_en = {'_自由流': '_free_flow', '_拥堵流': '_congested', '_饱和流': '_saturated'}
        suffix = state_en.get(tag, tag)
        for name, fn in P41 + P42 + P43 + P44:
            if name == '4.1-2_Search_time':
                continue          # 搜索时间只出现在 4.1 组合图 (b) 中
            is_tg = name == '4.3-2_Headways'
            is_tci = name == '4.4_TCI'
            is_pm = name == '4.3-1_Pm_and_task_segments'
            # 所有单图统一 7:6（论文页宽 15 cm，两列各 7 cm 正好放下）
            figsize = (7.0, 6.0)
            f1, a1 = plt.subplots(figsize=figsize)
            if is_tg:
                # 单图专用：左右半琴，左 lead、右 lag
                bar_tg(a1, df41)
            else:
                fn(a1)
            a1.set_title('')      # 单图不放顶部标题（论文里靠图注区分；组合图仍保留）
            if not is_tci:
                from matplotlib.ticker import MaxNLocator, MultipleLocator
                a1.xaxis.label.set_fontsize(FS(12))
                a1.yaxis.label.set_fontsize(FS(12))
                a1.tick_params(axis='y', labelsize=FS(11))
                if is_pm:
                    a1.tick_params(axis='x', labelsize=FS(11))
                    # 合并图里底部 (a)/(b) 要与横轴标题接近；标题略降一档
                    a1.xaxis.label.set_fontsize(FS(11))
                else:
                    # 单图同时用于“6 组并排”和“分状态 3 组”：6 组时缩小横轴标签
                    a1.tick_params(axis='x',
                                   labelsize=FS(8.5) if len(a1.get_xticks()) > 4 else FS(11))
                    if getattr(a1, '_tick_20', False):
                        a1.yaxis.set_major_locator(MultipleLocator(20))
                    else:
                        a1.yaxis.set_major_locator(MaxNLocator(nbins=4))
                for txt in a1.texts:
                    if not is_pm:
                        txt.set_fontsize(FS(9.5))
                leg = a1.get_legend()
                if leg is not None:
                    for txt in leg.get_texts():
                        txt.set_fontsize(FS(9.5))
            if is_tci:
                a1.tick_params(axis='x', labelsize=FS(8.5))
                a1.tick_params(axis='y', labelsize=FS(11))
                a1.xaxis.label.set_fontsize(FS(12))
                a1.yaxis.label.set_fontsize(FS(12))
                for txt in a1.texts:
                    txt.set_fontsize(FS(9.5))
            plt.tight_layout()
            if getattr(a1, '_pm_axes', False):
                if is_pm:
                    if getattr(a1, '_pm_reverse', False):
                        a1.set_xlim(100, 0)
                    else:
                        a1.set_xlim(0, 100)
                else:
                    _fit_pm_xlim(a1)
            f1.savefig(os.path.join(one_dir, f'{name}{suffix}.png'), dpi=300, bbox_inches='tight')
            pad_to_ratio(os.path.join(one_dir, f'{name}{suffix}.png'))
            plt.close(f1)

        # ③ 不再生成五地点/全状态混合图和 4.2 三合一横排图；
        #    论文只用按状态的 2×2、1×2 和单图。

    all_keys = group_keys(df41)

    for st in INCLUDE_STATES:
        keys = [(s, t) for s, t in all_keys if t == st]
        if not keys:
            continue
        sub = summ[summ['交通状态'] == st]
        draw(keys, [SITE_EN.get(s, s) for s, _ in keys], sub, by_state, f'_{st}')

    # 只同步论文直接使用的 7×6 单图到 Word 目录；不再生成五地点混合图
    from PIL import Image as PILImage
    word_dir = os.path.join(BASE, '图', '图_单图_SciencePlots')
    os.makedirs(word_dir, exist_ok=True)
    state_en = {'自由流': '_free_flow', '拥堵流': '_congested', '饱和流': '_saturated'}
    used_singles = ('4.3-1_Pm_and_task_segments',
                    '4.3-2_Headways', '4.4_TCI')
    for st in INCLUDE_STATES:
        suff = state_en.get(st, f'_{st}')
        for name in used_singles:
            src = os.path.join(by_state, '单图', f'{name}{suff}.png')
            if not os.path.exists(src):
                continue
            im = PILImage.open(src).convert('RGB')
            # 补成 7:6 后缩到 Word 用 1239×1062，写 450 dpi（原生 7×6 cm）
            ratio = 7.0 / 6.0
            if abs(im.width / im.height - ratio) > 0.005:
                if im.width / im.height < ratio:
                    nw = round(im.height * ratio)
                    canvas = PILImage.new('RGB', (nw, im.height), 'white')
                    canvas.paste(im, ((nw - im.width) // 2, 0))
                else:
                    nh = round(im.width / ratio)
                    canvas = PILImage.new('RGB', (im.width, nh), 'white')
                    canvas.paste(im, (0, (nh - im.height) // 2))
                im = canvas
            im = im.resize((1239, 1062), PILImage.LANCZOS)
            im.save(os.path.join(word_dir, f'{name}{suff}.png'), 'PNG', dpi=(450, 450))

    # 用 7:6 单图重拼按状态的合并图（2×2 / 1×2），保证面板与单图完全一致
    if USE_SCIENCE and KEEP_COLORS:
        try:
            import 拼合_四联图
            拼合_四联图.main()
        except Exception as e:
            print('  ⚠ 四联图拼合失败:', e)
    print(f'  图已输出到 {by_state}（按交通状态分）与 {word_dir}（7×6 单图）')


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f'v_target（按当前数据现算）: {SITE_V_TARGET}'
          + (f' | 状态覆盖 {SITE_STATE_V_TARGET}' if SITE_STATE_V_TARGET else ''))
    existing = load_existing()
    print(f'汇总表载入 {len(existing)} 条匝道车记录\n')

    A41, A42, A43, A44 = [], [], [], []
    for cfg in CONFIG:
        print(f'[{cfg[0]}]')
        r1, r2, r3, r4 = process_dataset(cfg, existing)
        if r1:
            A41 += r1; A42 += r2; A43 += r3; A44 += r4

    df41, df42 = pd.DataFrame(A41), pd.DataFrame(A42)
    df43, df44 = pd.DataFrame(A43), pd.DataFrame(A44)

    # 只保留需要分析的状态（饱和流默认排除，见 INCLUDE_STATES）
    n_all = len(df41)
    keep = df41['交通状态'].isin(INCLUDE_STATES)
    df41, df42, df43, df44 = df41[keep].copy(), df42[keep].copy(), df43[keep].copy(), df44[keep].copy()
    dropped = df41['交通状态'].value_counts().to_dict()
    print(f'\n按 INCLUDE_STATES={INCLUDE_STATES} 过滤：'
          f'{n_all} → {len(df41)} 辆（排除 {n_all - len(df41)} 辆）')

    summ = summarize(df41, df42, df43, df44)

    # 明细表按 地点 → 交通状态 → 车辆ID 排序，便于按状态切片
    order = {k: i for i, k in enumerate(group_keys(df41))}
    for df in (df41, df42, df43, df44):
        df['_o'] = [order.get((s, st), 999) for s, st in zip(df['地点'], df['交通状态'].fillna('未标注'))]
        df.sort_values(['_o', '车辆ID'], inplace=True)
        df.drop(columns='_o', inplace=True)
        df.reset_index(drop=True, inplace=True)

    df41.to_csv(os.path.join(BASE, '4.1_间隙搜索行为.csv'), index=False, encoding='utf-8-sig')
    df42.to_csv(os.path.join(BASE, '4.2_加速行为.csv'), index=False, encoding='utf-8-sig')
    df43.to_csv(os.path.join(BASE, '4.3_汇入行为.csv'), index=False, encoding='utf-8-sig')
    df44.to_csv(os.path.join(BASE, '4.4_驾驶任务压缩指标.csv'), index=False, encoding='utf-8-sig')
    summ.to_csv(os.path.join(BASE, '五地点汇总统计.csv'), index=False, encoding='utf-8-sig')

    xlsx = os.path.join(BASE, '第四章指标汇总.xlsx')
    with pd.ExcelWriter(xlsx, engine='openpyxl') as w:
        summ.to_excel(w, sheet_name='地点×状态汇总', index=False)
        df41.to_excel(w, sheet_name='4.1间隙搜索行为', index=False)
        df42.to_excel(w, sheet_name='4.2加速行为', index=False)
        df43.to_excel(w, sheet_name='4.3汇入行为', index=False)
        df44.to_excel(w, sheet_name='4.4TCI', index=False)
        for st in INCLUDE_STATES:
            sub = df41[df41['交通状态'] == st]
            if len(sub):
                sub.to_excel(w, sheet_name=f'4.1_{st}', index=False)

    make_plots(df41, df42, df43, df44, summ)

    print('\n' + '=' * 78)
    print('地点 × 交通状态 汇总')
    print('=' * 78)
    cols = ['地点', '交通状态', '车辆数', '4.1 搜索距离均值(m)', '4.1 搜索时间均值(s)',
            '4.1 横移检出率(%)', '4.2 速度缺口均值(km/h)', '4.2 a均值|a|(m/s²)',
            '4.3 汇入比例均值(%)', '4.3 比例>80%占比(%)', '4.3 剩余<10m占比(%)',
            '4.4 TCI均值(现行)', '4.4 TCI均值(间隙段起点口径)']
    print(summ[cols].to_string(index=False))
    print(f'\n已输出：4.1~4.4 明细 CSV（含交通状态列，已按地点/状态排序）、'
          f'五地点汇总统计.csv、第四章指标汇总.xlsx、图/')


if __name__ == '__main__':
    main()
