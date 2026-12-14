# -*- coding: utf-8 -*-
"""拥堵流匝道排队车辆数柱状图（10 km/h 阈值）。

每个地点两根柱：
  - 限间距：速度 <= 10 km/h 且与前车净间距 < 本车车长
  - 不限间距：速度 <= 10 km/h
实心柱高 = 平均排队车辆数；平均值到最大值之间用虚线空心柱体表示。
广园为 0744 + 0788 两段视频合并后的结果。

输出（与第四章其他单图一致）：
  图_science_tab10/按交通状态/单图/排队车辆数_柱状图.png   7x6 in, 300 dpi
  图/图_单图_SciencePlots/排队车辆数_柱状图.png            1239x1062, 450 dpi（Word 插入 7x6 cm）
  图/排队车辆数_柱状图.png                                 同 Word 版，方便直接取用
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PILImage

BASE = os.path.dirname(os.path.abspath(__file__))
ONE_DIR = os.path.join(BASE, '图_science_tab10', '按交通状态', '单图')
WORD_DIR = os.path.join(BASE, '图', '图_单图_SciencePlots')
ONE_PATH = os.path.join(ONE_DIR, '排队车辆数_柱状图.png')
WORD_PATH = os.path.join(WORD_DIR, '排队车辆数_柱状图.png')
ROOT_PATH = os.path.join(BASE, '图', '排队车辆数_柱状图.png')

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 20,
    'axes.labelsize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 16,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.minor.size': 2.5,
    'ytick.minor.size': 2.5,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

SITES = ['Guangyuan', 'RML', 'YTDJ']
# 平均 / 最大排队车辆数（<=10 km/h）
MEAN_LIM = np.array([4.5, 1.4, 1.8])    # 限间距：间距 < 本车车长
MAX_LIM = np.array([16, 6, 9])
MEAN_UNLIM = np.array([8.4, 2.9, 2.9])  # 不限间距
MAX_UNLIM = np.array([19, 9, 12])

COL_LIM = '#4C72B0'
COL_UNLIM = '#C44E52'

fig, ax = plt.subplots(figsize=(7, 6))
x = np.arange(len(SITES))
w = 0.34
off = 0.19

series = [
    (MEAN_LIM, MAX_LIM, COL_LIM, 'With spacing limit', -off),
    (MEAN_UNLIM, MAX_UNLIM, COL_UNLIM, 'Without spacing limit', +off),
]

for means, maxs, color, label, shift in series:
    pos = x + shift
    # 实心柱：柱高为最大排队车辆数
    ax.bar(pos, maxs, width=w, color=color, alpha=0.55,
           edgecolor='none', label=label, zorder=2)
    # 横线：平均排队车辆数
    ax.hlines(means, pos - w / 2, pos + w / 2, color='black',
              linewidth=1.5, zorder=4)
    # 数值标注：平均在横线上方，最大在柱顶
    for p, m, M in zip(pos, means, maxs):
        ax.text(p, m + 0.3, f'{m:.1f}', ha='center', va='bottom',
                fontsize=13.5, color='black', zorder=5,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.8))
        ax.text(p, M + 0.35, f'{M:.0f}', ha='center', va='bottom',
                fontsize=13.5, color=color, zorder=5)

ax.set_xticks(x)
ax.set_xticklabels(SITES)
ax.set_ylabel('Queue length (veh)')
ax.set_ylim(0, 22)
ax.set_yticks(np.arange(0, 21, 5))
ax.set_xlim(-0.5, len(SITES) - 0.5)
ax.grid(axis='y', alpha=0.3, zorder=0)
ax.set_axisbelow(True)

from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([0], [0], color='black', lw=1.5))
labels.append('Mean')
ax.legend(handles, labels, loc='upper right', frameon=True, framealpha=0.9,
          handlelength=1.5, borderpad=0.5, labelspacing=0.4)
ax.text(0.015, 0.985, 'Speed $\\leq$ 10 km/h\nBar: max; line: mean',
        transform=ax.transAxes, ha='left', va='top',
        fontsize=12.5, color='0.25', linespacing=1.35)

fig.tight_layout()
os.makedirs(ONE_DIR, exist_ok=True)
os.makedirs(WORD_DIR, exist_ok=True)
fig.savefig(ONE_PATH, dpi=300, bbox_inches='tight')
plt.close(fig)

# 与第四章单图一致：补成 7:6，再缩到 Word 用 1239x1062 @450 dpi（7x6 cm）
im = PILImage.open(ONE_PATH).convert('RGB')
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
im.save(ONE_PATH, 'PNG', dpi=(300, 300))

word = im.resize((1239, 1062), PILImage.LANCZOS)
word.save(WORD_PATH, 'PNG', dpi=(450, 450))
word.save(ROOT_PATH, 'PNG', dpi=(450, 450))

print('single:', ONE_PATH, PILImage.open(ONE_PATH).size)
print('word  :', WORD_PATH, word.size, word.info.get('dpi'))
print('root  :', ROOT_PATH, word.size, word.info.get('dpi'))
