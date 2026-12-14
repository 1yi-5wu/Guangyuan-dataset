# -*- coding: utf-8 -*-
"""
速度/加速度曲线绘制工具 · PyQt5 专业版
--------------------------------------
左图右栏：左侧曲线预览（PNG渲染+俯视图对照），右侧选数据/片段/车辆。
星标车辆持久化保存到 星标车辆.json。

运行：
    D:/anaconda/python.exe 速度加速度曲线_Pro.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
# 图内文字：与第四章单图一致的衬线字体（SciencePlots 的 STIX/Times），按钮等界面文字仍为中文
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['STIXGeneral', 'Times New Roman',
                                    'SimHei', 'Microsoft YaHei', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['axes.formatter.use_mathtext'] = True

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout,
                             QVBoxLayout, QPushButton, QFileDialog, QListWidget,
                             QListWidgetItem, QLabel, QStatusBar, QComboBox,
                             QRadioButton, QButtonGroup, QSplitter, QMessageBox,
                             QFrame, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox)
from PyQt5.QtGui import QBrush, QColor

_here = os.path.dirname(os.path.abspath(__file__))
import glob as _glob

# ── 内联业务函数（不再依赖外部 速度加速度曲线.py）──
SEG_COLORS = ['#FFE0B2', '#C8E6C9', '#BBDEFB', '#F8BBD0', '#D1C4E9', '#FFCCBC', '#B2DFDB', '#F0F4C3']
LANE_NAMES = {1: '车道1', 2: '车道2', 3: '车道3', 4: '车道4', 5: '匝道'}
# 图内英文标注（界面仍用上面的中文）
LANE_EN = {1: 'Lane 1', 2: 'Lane 2', 3: 'Lane 3', 4: 'Lane 4', 5: 'Ramp'}
# 是否标注驾驶任务区段划分（色带/多边形/分段名）的默认值；
# 运行时由右栏复选框「显示任务区段划分」控制，导出图跟随该开关
SHOW_SEGMENTS_DEFAULT = False
# ── 导出图字号（pt）──
# 论文插图宽度 14.65 cm；导出画布固定 13 in @150 dpi = 1950 px。
# 按这个比例印出来，18 / 16.5 / 14.5 pt 约为 8.0 / 7.3 / 6.4 pt，
# 与第四章单图的轴标题 8.0、刻度 7.4、标注 6.4 一致。
EXPORT_FIG_W = 13.0                                      # 英寸
EXPORT_FIG_DPI = 150
EXPORT_TARGET_W = int(EXPORT_FIG_W * EXPORT_FIG_DPI)      # 1950 px
EXPORT_TARGET_CM = 14.65                                  # 论文里的插图宽度
EXPORT_META_DPI = round(EXPORT_TARGET_W / (EXPORT_TARGET_CM / 2.54))  # ≈338 dpi
F_LABEL = 23.0                                            # 轴标题、图标题
F_TICK = 21.5                                             # 刻度数字
F_LEGEND = 19.0                                           # 图例、统计框、分段名


# 俯视图背景透明度（0=全透明，1=不透明）；调小 = 背景更淡
BG_ALPHA = 0.60
SEG_EN = {'初始操纵段': 'Initial maneuver', '加速段': 'Acceleration',
          '间隙搜索段': 'Gap search', '汇流操纵段': 'Merge steering',
          '汇入失败段': 'Abort'}


def seg_en(name):
    """分段名 → 英文（未知名称原样返回）"""
    return SEG_EN.get(name, name)


def lane_seq_en(g):
    """按出现顺序拼车道英文名，如 'Ramp/Lane 4'"""
    seen = []
    if 'LaneID' in g.columns:
        for l in g['LaneID'].values:
            l = int(l)
            if l not in seen:
                seen.append(l)
    return '/'.join(LANE_EN.get(v, f'Lane {v}') for v in seen) or '?'


# ── 轨迹/方向箭头样式 ─────────────────────────────────────
TRAJ_COLOR = '#e02020'
TRAJ_LW = 2.5
ARROW_COLOR = '#ff0000'


def draw_trajectory_line(ax, pts):
    """细红色轨迹线（只作路径参考，视觉重点放在箭头上）。"""
    ax.plot(pts[:, 0], pts[:, 1], color=TRAJ_COLOR, lw=TRAJ_LW,
            solid_capstyle='round', solid_joinstyle='round', zorder=10)


def add_direction_arrows(ax, pts, fracs=(0.2, 0.4, 0.6, 0.8),
                         head_len=48, head_half=26):
    """沿轨迹等距画几个 V 形红色箭头头部；箭杆由轨迹本身充当。

    只画箭头两翼，不画额外箭杆，避免在轨迹弯曲处出现“偏离原轨迹”的直线/抖动。
    """
    n = len(pts)
    if n < 8:
        return
    for k, f in enumerate(fracs):
        i = int(n * f)
        j0 = max(0, i - 3)
        j1 = min(n - 1, i + 3)
        d = np.asarray(pts[j1], dtype=float) - np.asarray(pts[j0], dtype=float)
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        u = d / L
        nv = np.array([-u[1], u[0]], dtype=float)
        tip = np.asarray(pts[i], dtype=float)
        # 轻微不对称，模拟手绘；但不改变箭头位置和方向
        l1 = head_len * (1.0 + 0.06 * np.sin(i * 0.7))
        l2 = head_len * (1.0 - 0.06 * np.cos(i * 0.9))
        w1 = head_half * (1.0 + 0.08 * np.sin(i * 1.1))
        w2 = head_half * (1.0 - 0.08 * np.cos(i * 1.3))
        p1 = tip - u * l1 + nv * w1
        p2 = tip - u * l2 - nv * w2
        ax.plot([p1[0], tip[0], p2[0]], [p1[1], tip[1], p2[1]],
                color=ARROW_COLOR, lw=2.6, solid_capstyle='round',
                solid_joinstyle='round', zorder=14)


def load_accel_folder(folder):
    pattern = os.path.join(folder, '**', '*_with_accel.csv')
    files = sorted(_glob.glob(pattern, recursive=True))
    if not files:
        files = sorted(_glob.glob(os.path.join(folder, '*_with_accel.csv')))
    if not files:
        print(f'⚠ 未找到 *_with_accel.csv: {folder}')
        return {}
    return {os.path.basename(f).replace('_with_accel.csv', ''): pd.read_csv(f, encoding='utf-8-sig') for f in files}


def prepare_trajectory(g, current_file=''):
    """绘图前的轨迹预处理：
    1. 龙潭数据剔除 speed_smooth > 120 的飞天点
    2. 自动检测 x 方向：若 x 递增（如龙潭"下"数据），镜像 x 使其递减（与其他数据一致）
    返回 (处理后的 g, mirror_xmax)。
    mirror_xmax 不为 None 时表示做了镜像，区段背景的 vertices_pix 也需用此值镜像。
    """
    g = g.copy()
    mirror_xmax = None
    is_longtan = '龙潭' in current_file or 'longtan' in current_file.lower()
    # 1. 龙潭：剔除速度 >120 的点
    if is_longtan and 'speed_smooth(km/h)' in g.columns:
        mask = g['speed_smooth(km/h)'].isna() | (g['speed_smooth(km/h)'] <= 120)
        n_drop = int((~mask).sum())
        if n_drop > 0:
            g = g[mask].reset_index(drop=True)
    # 2. 自动镜像：检测 x 方向
    if 'x-axis position(pix)' in g.columns and len(g) > 5:
        x_pix = g['x-axis position(pix)'].values
        # 用首尾比较判断方向
        if x_pix[-1] > x_pix[0]:
            # x 递增 → 镜像（用 max - x）
            mirror_xmax = float(x_pix.max())
            g['x-axis position(pix)'] = mirror_xmax - g['x-axis position(pix)']
            if 'x-axis position(m)' in g.columns:
                xm = float(g['x-axis position(m)'].max())
                g['x-axis position(m)'] = xm - g['x-axis position(m)']
    return g, mirror_xmax


def list_vehicles(df, top_n=30):
    rows = []
    for vid, g in df.groupby('VehicleID'):
        if 'acceleration(m/s²)' in g.columns and g['acceleration(m/s²)'].dropna().empty:
            continue
        cls = g['Class'].iloc[0] if 'Class' in g.columns else '?'
        lanes = g['LaneID'].unique().tolist() if 'LaneID' in g.columns else []
        avg_speed = g['speed_smooth(km/h)'].mean() if 'speed_smooth(km/h)' in g.columns else 0
        rows.append({'VehicleID': int(vid), 'frames': len(g), 'class': cls,
                     'lanes': '/'.join(str(int(l)) for l in lanes) if lanes else '?',
                     'avg_speed': round(avg_speed, 1) if pd.notna(avg_speed) else 0})
    info = pd.DataFrame(rows)
    return info.sort_values('VehicleID', ascending=True).head(top_n) if not info.empty else info


def load_segments(json_path):
    if not json_path or not os.path.exists(json_path):
        return []
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f).get('segments', [])


STAR_FILE = os.path.join(_here, '星标车辆.json')


class CurveWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('速度/加速度曲线绘制 Pro')
        self.resize(1500, 900)

        self.data_root = None
        self.datasets = {}
        self.segments = []
        self.seg_name = None
        self._mirror_xmax = None   # 镜像标记（None=未镜像；数值=镜像用的xmax）
        self.x_mode = 'position'
        self._all_vehicles = pd.DataFrame()
        self._seg_img_path = None
        self._starred = self._load_stars()
        self._cleaned_df = None   # 加载的清洗后数据（None=用原始）
        self._hover_x = None
        self._hover_speed = None
        self._hover_accel = None
        self._hover_ax_sp = None
        self._hover_ax_acc = None
        self._hover_annotation = None

        self._init_ui()
        self.data_root = _here
        self._refresh_data_combo()

    def _load_stars(self):
        if os.path.exists(STAR_FILE):
            try:
                with open(STAR_FILE, 'r', encoding='utf-8') as f:
                    return {k: set(v) for k, v in json.load(f).items()}
            except Exception:
                pass
        return {}

    def _save_stars(self):
        data = {k: sorted(list(v)) for k, v in self._starred.items()}
        try:
            with open(STAR_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _init_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        layout = QHBoxLayout(central); layout.setContentsMargins(4, 4, 4, 4)
        splitter = QSplitter(Qt.Horizontal); layout.addWidget(splitter)

        # 左侧 canvas + 工具栏（工具栏有平移/缩放按钮）
        self.fig = Figure(figsize=(12, 7), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.toolbar)
        left_layout.addWidget(self.canvas)
        splitter.addWidget(left_widget)

        # 右侧面板
        panel = QWidget(); panel.setFixedWidth(460)
        pl = QVBoxLayout(panel); pl.setContentsMargins(6, 6, 6, 6)

        # 数据根目录
        pl.addWidget(QLabel('数据根目录：'))
        pr = QHBoxLayout()
        self.lbl_path = QLabel('（未选择）'); self.lbl_path.setWordWrap(True); self.lbl_path.setStyleSheet('color:#666;')
        pr.addWidget(self.lbl_path, 1)
        btn_browse = QPushButton('浏览...'); btn_browse.clicked.connect(self._browse_root); pr.addWidget(btn_browse)
        pc = QWidget(); pc.setLayout(pr); pl.addWidget(pc)
        pl.addWidget(self._hsep())

        # 片段
        pl.addWidget(QLabel('片段：'))
        self.combo_seg = QComboBox()
        self.combo_seg.currentIndexChanged.connect(self._on_seg_changed)
        pl.addWidget(self.combo_seg)
        self.lbl_segjson = QLabel('分段：未加载'); self.lbl_segjson.setStyleSheet('color:#999;')
        pl.addWidget(self.lbl_segjson)
        pl.addWidget(self._hsep())

        # 车辆列表
        pl.addWidget(QLabel('车辆（点选画图，★为已标记）：'))
        sr = QHBoxLayout()
        self.edit_search = QLineEdit(); self.edit_search.setPlaceholderText('搜索：ID/车型/车道...')
        self.edit_search.textChanged.connect(self._filter_vehicles); sr.addWidget(self.edit_search, 1)
        self.btn_star = QPushButton('★'); self.btn_star.setFixedWidth(40)
        self.btn_star.setStyleSheet('QPushButton{font-size:18px; color:#FFB300;}')
        self.btn_star.clicked.connect(self._toggle_star); sr.addWidget(self.btn_star)
        sc = QWidget(); sc.setLayout(sr); pl.addWidget(sc)
        self.lbl_vcount = QLabel(''); self.lbl_vcount.setStyleSheet('color:#666; font-size:11px;')
        pl.addWidget(self.lbl_vcount)
        self.list_vehicles = QListWidget()
        self.list_vehicles.currentItemChanged.connect(self._on_vehicle_selected)
        self.list_vehicles.itemDoubleClicked.connect(lambda _: self._toggle_star())
        pl.addWidget(self.list_vehicles, 1)
        pl.addWidget(self._hsep())

        # 横轴
        pl.addWidget(QLabel('横轴：'))
        mr = QHBoxLayout()
        self.rb_pos = QRadioButton('位置(像素)'); self.rb_time = QRadioButton('时间(秒)')
        self.rb_pos.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.rb_pos, 0); self.mode_group.addButton(self.rb_time, 1)
        self.rb_pos.toggled.connect(self._on_mode_changed)
        mr.addWidget(self.rb_pos); mr.addWidget(self.rb_time)
        mc = QWidget(); mc.setLayout(mr); pl.addWidget(mc)

        # 去首尾
        tr = QHBoxLayout(); tr.addWidget(QLabel('去首尾'))
        self.spin_trim = QSpinBox(); self.spin_trim.setRange(0, 100); self.spin_trim.setValue(7)
        self.spin_trim.setSuffix(' 帧'); self.spin_trim.setToolTip('去掉首尾各N帧（边缘效应）')
        self.spin_trim.valueChanged.connect(lambda _: self._draw_current())
        tr.addWidget(self.spin_trim); tc = QWidget(); tc.setLayout(tr); pl.addWidget(tc)

        # 车道筛选
        pl.addWidget(QLabel('车道筛选（筛选上方车辆列表）：'))
        self.lane_checks_container = QWidget()
        self.lane_checks_layout = QHBoxLayout(self.lane_checks_container)
        self.lane_checks_layout.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.lane_checks_container)
        self.lane_checkboxes = {}
        self.lane_none_label = QLabel('（选片段后显示车道）'); self.lane_none_label.setStyleSheet('color:#999;')
        self.lane_checks_layout.addWidget(self.lane_none_label)

        # 驾驶任务区段划分（色带 / 俯视图多边形）：默认不显示，勾上才画
        self.chk_show_seg = QCheckBox('显示任务区段划分（色带/多边形）')
        self.chk_show_seg.setChecked(SHOW_SEGMENTS_DEFAULT)
        self.chk_show_seg.stateChanged.connect(lambda _: self._draw_current())
        pl.addWidget(self.chk_show_seg)

        # 显示模式切换
        pl.addWidget(QLabel('显示模式：'))
        mode2_row = QHBoxLayout()
        self.rb_interactive = QRadioButton('交互(悬停看数值)')
        self.rb_compare = QRadioButton('对照(俯视图)')
        self.rb_compare.setChecked(True)   # 默认打开俯拍对照模式
        self.display_group = QButtonGroup(self)
        self.display_group.addButton(self.rb_interactive, 0)
        self.display_group.addButton(self.rb_compare, 1)
        self.rb_interactive.toggled.connect(lambda _: self._draw_current())
        self.rb_compare.toggled.connect(lambda _: self._draw_current())
        mode2_row.addWidget(self.rb_interactive)
        mode2_row.addWidget(self.rb_compare)
        m2c = QWidget(); m2c.setLayout(mode2_row); pl.addWidget(m2c)

        # 旋转+缩放
        rot_row = QHBoxLayout()
        rot_row.addWidget(QLabel('旋转：'))
        self.spin_rotate = QSpinBox(); self.spin_rotate.setRange(0, 270)
        self.spin_rotate.setSingleStep(90); self.spin_rotate.setValue(0)
        self.spin_rotate.setSuffix('°'); self.spin_rotate.setWrapping(True)
        self.spin_rotate.valueChanged.connect(lambda _: self._draw_current())
        rot_row.addWidget(self.spin_rotate)
        rot_row.addSpacing(12)
        rot_row.addWidget(QLabel('缩放：'))
        self.spin_zoom = QDoubleSpinBox(); self.spin_zoom.setRange(1.0, 10.0)
        self.spin_zoom.setSingleStep(0.1); self.spin_zoom.setValue(1.0)
        self.spin_zoom.setSuffix('x'); self.spin_zoom.setDecimals(1)
        self.spin_zoom.valueChanged.connect(lambda _: self._draw_current())
        rot_row.addWidget(self.spin_zoom)
        rc = QWidget(); rc.setLayout(rot_row); pl.addWidget(rc)
        pl.addWidget(self._hsep())

        pl.addWidget(self._hsep())

        # 加载清洗后数据
        self.btn_load_clean = QPushButton('加载清洗后数据（CSV）')
        self.btn_load_clean.clicked.connect(self._load_cleaned)
        pl.addWidget(self.btn_load_clean)
        self.lbl_loaded = QLabel('数据源：原始')
        self.lbl_loaded.setStyleSheet('color:#999; font-size:11px;')
        pl.addWidget(self.lbl_loaded)
        self._cleaned_df = None   # 加载的清洗后数据

        # 保存
        self.btn_save = QPushButton('保存图片（曲线 + 轨迹 合并）')
        self.btn_save.setMinimumHeight(36)
        self.btn_save.setStyleSheet('QPushButton{background-color:#4CAF50;color:white;font-weight:bold;font-size:13px;border-radius:4px;}')
        self.btn_save.clicked.connect(self._save_png)
        pl.addWidget(self.btn_save)

        splitter.addWidget(panel)
        splitter.setSizes([1040, 460])

        self.status = QStatusBar(); self.setStatusBar(self.status)
        self.status.showMessage('就绪。选择数据目录→片段→车辆，自动画图。')

    def _hsep(self):
        f = QFrame(); f.setFrameShape(QFrame.HLine); return f

    def _browse_root(self):
        d = QFileDialog.getExistingDirectory(self, '选择数据根目录', self.data_root or _here)
        if d:
            self.data_root = d; self.lbl_path.setText(d); self._refresh_data_combo()

    def _refresh_data_combo(self):
        self.lbl_path.setText(self.data_root)
        self.datasets = load_accel_folder(self.data_root) if self.data_root else {}
        self.combo_seg.clear()
        if not self.datasets:
            self.status.showMessage('⚠ 未找到 *_with_accel.csv'); return
        for name in sorted(self.datasets.keys()):
            self.combo_seg.addItem(name)
        self.status.showMessage(f'加载 {len(self.datasets)} 个片段')

    def _on_seg_changed(self, idx):
        if idx < 0 or not self.datasets: return
        self.seg_name = self.combo_seg.currentText()
        df = self.datasets[self.seg_name]
        self.segments = self._find_segment_json(self.seg_name)
        if self.segments:
            self.lbl_segjson.setText(f'分段: {", ".join(s["name"] for s in self.segments)} ({len(self.segments)}段)')
            self.lbl_segjson.setStyleSheet('color:#2196F3;')
        else:
            self.lbl_segjson.setText('分段: 未加载（无背景）'); self.lbl_segjson.setStyleSheet('color:#999;')
        self._refresh_vehicle_list(df)
        self._rebuild_lane_checks(df)
        self.status.showMessage(f'片段 {self.seg_name}: {df["VehicleID"].nunique()} 辆车')

    def _find_segment_json(self, seg_name):
        import glob
        self._seg_img_path = None
        for pat in [os.path.join(self.data_root, '**', f'{seg_name}_分段.json'),
                    os.path.join(self.data_root, '**', f'{seg_name}*分段*.json')]:
            files = glob.glob(pat, recursive=True)
            if files:
                try:
                    with open(files[0], 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    img_p = data.get('image_path', '')
                    if img_p and os.path.exists(img_p):
                        self._seg_img_path = img_p
                    else:
                        base = os.path.dirname(files[0])
                        for ext in ['.png', '.jpg']:
                            cand = os.path.join(base, seg_name + ext)
                            if os.path.exists(cand): self._seg_img_path = cand; break
                except Exception: pass
                return load_segments(files[0])
        return []

    def _refresh_vehicle_list(self, df):
        self._all_vehicles = list_vehicles(df, top_n=99999)
        self._filter_vehicles('')

    def _filter_vehicles(self, keyword):
        self.list_vehicles.clear()
        kw = keyword.strip().lower()
        sel_lanes = self._selected_lanes()
        starred = self._starred.get(self.seg_name, set())
        count = 0; star_count = 0
        for _, row in self._all_vehicles.iterrows():
            vid = int(row['VehicleID'])
            is_star = vid in starred
            prefix = '★ ' if is_star else '  '
            text = f'{prefix}V{vid}  {int(row["frames"])}帧  {row["class"]}  车道{row["lanes"]}  {row["avg_speed"]}km/h'
            if kw and kw not in text.lower(): continue
            if sel_lanes:
                veh_lanes = set(int(x) for x in str(row['lanes']).split('/'))
                if not veh_lanes.intersection(sel_lanes): continue
            item = QListWidgetItem(text); item.setData(Qt.UserRole, vid)
            if is_star:
                item.setBackground(QBrush(QColor(255, 248, 200))); star_count += 1
            self.list_vehicles.addItem(item); count += 1
        self.lbl_vcount.setText(f'共 {len(self._all_vehicles)} 辆，显示 {count} 辆（★{star_count}）')

    def _toggle_star(self):
        vid = self._current_vid()
        if vid is None: return
        starred = self._starred.setdefault(self.seg_name, set())
        if vid in starred:
            starred.discard(vid); self.status.showMessage(f'取消标记 V{vid}')
        else:
            starred.add(vid); self.status.showMessage(f'★ 已标记 V{vid}')
        self._save_stars()
        self._filter_vehicles(self.edit_search.text())
        for i in range(self.list_vehicles.count()):
            if self.list_vehicles.item(i).data(Qt.UserRole) == vid:
                self.list_vehicles.setCurrentRow(i); break

    def _rebuild_lane_checks(self, df):
        for cb in self.lane_checkboxes.values(): cb.deleteLater()
        self.lane_checkboxes.clear()
        if self.lane_none_label is not None:
            self.lane_none_label.deleteLater(); self.lane_none_label = None
        lanes = sorted(df['LaneID'].dropna().unique().tolist())
        lane_names = {1:'车道1',2:'车道2',3:'车道3',4:'车道4',5:'匝道(5)'}
        for lane in lanes:
            lane = int(lane)
            cb = QCheckBox(lane_names.get(lane, f'车道{lane}'))
            cb.setChecked(False)
            cb.stateChanged.connect(lambda _: self._filter_vehicles(self.edit_search.text()))
            self.lane_checks_layout.addWidget(cb)
            self.lane_checkboxes[lane] = cb
        self.lane_checks_container.update()

    def _selected_lanes(self):
        sel = [lane for lane, cb in self.lane_checkboxes.items() if cb.isChecked()]
        return sel if sel else None

    def _on_mode_changed(self):
        self.x_mode = 'position' if self.rb_pos.isChecked() else 'time'
        self._draw_current()

    def _on_vehicle_selected(self, curr, prev):
        if curr is None: return
        self._draw_current()

    def _current_vid(self):
        item = self.list_vehicles.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _get_df(self):
        """获取当前数据源：优先用清洗后数据，否则用原始"""
        if self.seg_name is None: return None
        if self._cleaned_df is not None:
            return self._cleaned_df
        return self.datasets.get(self.seg_name)

    def _load_cleaned(self):
        """加载清洗后的 CSV 文件"""
        path, _ = QFileDialog.getOpenFileName(
            self, '选择清洗后的 CSV 文件', self.data_root or _here,
            'CSV (*.csv);;所有文件 (*)')
        if not path: return
        try:
            self._cleaned_df = pd.read_csv(path, encoding='utf-8-sig')
            self.lbl_loaded.setText(f'数据源：清洗后（{os.path.basename(path)}）')
            self.lbl_loaded.setStyleSheet('color:#4CAF50; font-size:11px;')
            self.status.showMessage(f'已加载清洗后数据: {len(self._cleaned_df)} 行')
            # 刷新车辆列表
            self._all_vehicles = list_vehicles(self._cleaned_df, top_n=99999)
            self._filter_vehicles('')
        except Exception as e:
            QMessageBox.warning(self, '错误', f'加载失败: {e}')

    def _draw_current(self):
        if not self.seg_name: return
        # 对照模式：用 PNG 渲染（带俯视图），不可悬停
        if self.rb_compare.isChecked():
            self._draw_compare()
            return
        # 交互模式：直接在 canvas 画，可悬停
        self._draw_interactive()

    def _draw_compare(self):
        """对照模式：直接在 canvas 画曲线+俯视图"""
        vid = self._current_vid()
        if vid is None: return
        df = self._get_df()
        if df is None: return
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        g = g.dropna(subset=['acceleration(m/s²)', 'speed_smooth(km/h)']).reset_index(drop=True)
        g, self._mirror_xmax = prepare_trajectory(g, self.seg_name)   # 龙潭剔飞天+自动镜像
        if len(g) < 5:
            self.status.showMessage(f'⚠ V{vid} 数据不足'); return
        trim = self.spin_trim.value()
        if len(g) > 2 * trim + 5:
            g = g.iloc[trim: -trim].reset_index(drop=True)

        if self.x_mode == 'position':
            x = g['x-axis position(pix)'].values; xlabel = 'Road position (px)'
        else:
            x = g['Time(s)'].values; xlabel = 'Time (s)'
        speed = g['speed_smooth(km/h)'].values
        accel = g['acceleration(m/s²)'].values

        # 判断是否有俯视图
        show_ov = self._seg_img_path is not None and os.path.exists(self._seg_img_path)
        self.fig.clear()
        if show_ov:
            # 2个子图：上方速度+加速度双轴，下方俯视图
            import matplotlib.gridspec as gridspec
            gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1.4], hspace=0.45, figure=self.fig)
            ax_sp = self.fig.add_subplot(gs[0])
            ax_acc = ax_sp.twinx()   # 加速度和速度共用x轴（双y轴）
        else:
            ax_sp = self.fig.add_subplot(2, 1, 1)
            ax_acc = self.fig.add_subplot(2, 1, 2)
            self.fig.subplots_adjust(hspace=0.3)

        # 分段背景（受「显示任务区段划分」开关控制）
        if self._seg_on() and self.segments:
            for i, seg in enumerate(self.segments):
                color = SEG_COLORS[i % len(SEG_COLORS)]
                verts = seg.get('vertices_pix', [])
                if verts:
                    xs_v = [v[0] for v in verts]
                    if self._mirror_xmax is not None:
                        xs_v = [self._mirror_xmax - x for x in xs_v]
                    ax_sp.axvspan(min(xs_v), max(xs_v), alpha=0.25, color=color, zorder=0)

        # 速度
        ax_sp.plot(x, speed, color='#1f77b4', lw=2.2, zorder=5, label='Speed')
        ax_sp.set_ylim(20, 100); ax_sp.set_ylabel('Speed (km/h)', color='#1f77b4', fontsize=15)
        ax_sp.tick_params(axis='y', labelcolor='#1f77b4')
        import matplotlib.ticker as mticker
        ax_sp.yaxis.set_major_locator(mticker.MultipleLocator(10))
        ax_sp.grid(True, linestyle='--', alpha=0.3)

        # 加速度（双轴：和速度共用x轴）
        ax_acc.plot(x, accel, color='#d62728', lw=1.5, alpha=0.9, zorder=5, label='Acceleration')
        ax_acc.axhline(0, color='#d62728', ls='--', lw=0.8, alpha=0.5)
        ax_acc.set_ylim(-7, 7); ax_acc.set_ylabel('Acceleration (m/s$^2$)', color='#d62728', fontsize=15)
        ax_acc.tick_params(axis='y', labelcolor='#d62728')
        ax_acc.yaxis.set_major_locator(mticker.MultipleLocator(2))

        # 速度/加速度合并图例（双轴各自的有 handle，手动合并）
        _h1, _l1 = ax_sp.get_legend_handles_labels()
        _h2, _l2 = ax_acc.get_legend_handles_labels()
        leg = ax_sp.legend(_h1 + _h2, _l1 + _l2, fontsize=11, loc='upper left', framealpha=.9)
        leg.set_zorder(20)

        if self.x_mode == 'position':
            ax_sp.invert_xaxis()

        cls = g['Class'].iloc[0] if 'Class' in g.columns else '?'
        lane_name = lane_seq_en(g)
        ax_sp.set_title(f'V{vid} ({cls}, {lane_name})', fontsize=16)

        # 俯视图
        if show_ov:
            from matplotlib.patches import Polygon as MplPolygon
            from PIL import Image as PILImage
            img = PILImage.open(self._seg_img_path)
            img_w, img_h = img.size
            rot = self.spin_rotate.value(); zoom = self.spin_zoom.value()
            img_rot = img.convert('RGB').rotate(-rot, expand=True) if rot != 0 else img.convert('RGB')
            xlim, ylim = img_rot.size
            if show_ov:
                ax_ov = self.fig.add_subplot(gs[1])
            else:
                ax_ov = self.fig.add_axes([0.1, 0.05, 0.85, 0.35])
            ax_ov.imshow(np.array(img_rot), alpha=BG_ALPHA)
            if zoom > 1.0:
                cx, cy = xlim/2, ylim/2
                ax_ov.set_xlim(cx - xlim/(2*zoom), cx + xlim/(2*zoom))
                ax_ov.set_ylim(cy + ylim/(2*zoom), cy - ylim/(2*zoom))
            else:
                ax_ov.set_xlim(0, xlim); ax_ov.set_ylim(ylim, 0)
            def tp(px, py):
                if rot == 0: return (px, py)
                cx2, cy2 = img_w/2, img_h/2; dx, dy = px-cx2, py-cy2
                if rot == 90: return (cx2+dy, cy2-dx)
                elif rot == 180: return (cx2-dx, cy2-dy)
                elif rot == 270: return (cx2-dy, cy2+dx)
                return (px, py)
            for i, seg in enumerate(self.segments if self._seg_on() else []):
                verts = seg.get('vertices_pix', [])
                if len(verts) < 3: continue
                color = SEG_COLORS[i % len(SEG_COLORS)]
                if self._mirror_xmax is not None:
                    verts = [(self._mirror_xmax - v[0], v[1]) for v in verts]
                vr = [tp(v[0], v[1]) for v in verts]
                ax_ov.add_patch(MplPolygon(vr, closed=True, facecolor=color, edgecolor='orangered', alpha=0.4, linewidth=1.5))
                cx_v = np.mean([v[0] for v in vr]); cy_v = np.mean([v[1] for v in vr])
                ax_ov.text(cx_v, cy_v, seg_en(seg['name']), ha='center', va='center', fontsize=9, fontweight='bold', color='white',
                           bbox=dict(boxstyle='round,pad=0.2', facecolor=color, edgecolor='gray', alpha=0.8))
            xs = g['x-axis position(pix)'].values; ys = g['y-axis position(pix)'].values
            pts = np.array([tp(xs[i], ys[i]) for i in range(len(xs))])
            if len(pts) > 1:
                draw_trajectory_line(ax_ov, pts)
                add_direction_arrows(ax_ov, pts)
                ax_ov.scatter([pts[0,0]], [pts[0,1]], marker='o', c='lime', s=120, edgecolors='black', linewidths=1.5, zorder=12)
                ax_ov.scatter([pts[-1,0]], [pts[-1,1]], marker='s', c='red', s=120, edgecolors='black', linewidths=1.5, zorder=12)
            ax_ov.set_xlabel('Road position (px)', fontsize=12)
            ax_ov.set_title(f'Overhead view (rot {rot}°, zoom {zoom:.1f}×)', fontsize=12)

        self.canvas.draw()
        ml = '位置' if self.x_mode == 'position' else '时间'
        self.status.showMessage(f'V{vid} [{ml}] 对照模式 | {len(g)}帧')

    def _draw_interactive(self):
        """交互模式：直接在 canvas 画，可悬停看数值"""
        vid = self._current_vid()
        if vid is None: return
        df = self._get_df()
        if df is None: return
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        g = g.dropna(subset=['acceleration(m/s²)', 'speed_smooth(km/h)']).reset_index(drop=True)
        g, self._mirror_xmax = prepare_trajectory(g, self.seg_name)   # 龙潭剔飞天+自动镜像
        if len(g) < 5:
            self.status.showMessage(f'⚠ V{vid} 数据不足'); return
        trim = self.spin_trim.value()
        if len(g) > 2 * trim + 5:
            g = g.iloc[trim: -trim].reset_index(drop=True)

        # 横轴数据
        if self.x_mode == 'position':
            x = g['x-axis position(pix)'].values; xlabel = 'Road position (px)'
        else:
            x = g['Time(s)'].values; xlabel = 'Time (s)'
        speed = g['speed_smooth(km/h)'].values
        accel = g['acceleration(m/s²)'].values

        # 交互模式：两个子图（速度+加速度），无俯视图
        self.fig.clear()
        ax_sp = self.fig.add_subplot(2, 1, 1)
        ax_acc = self.fig.add_subplot(2, 1, 2)
        self.fig.subplots_adjust(hspace=0.3)

        # 分段背景（受「显示任务区段划分」开关控制）
        if self._seg_on() and self.segments:
            for i, seg in enumerate(self.segments):
                color = SEG_COLORS[i % len(SEG_COLORS)]
                verts = seg.get('vertices_pix', [])
                if verts:
                    xs_v = [v[0] for v in verts]
                    if self._mirror_xmax is not None:
                        xs_v = [self._mirror_xmax - x for x in xs_v]
                    ax_sp.axvspan(min(xs_v), max(xs_v), alpha=0.25, color=color, zorder=0)

        # 速度曲线
        ax_sp.plot(x, speed, color='#1f77b4', lw=2.2, zorder=5, label='Speed')
        ax_sp.set_ylim(20, 100)
        ax_sp.set_ylabel('Speed (km/h)', color='#1f77b4', fontsize=15)
        ax_sp.tick_params(axis='y', labelcolor='#1f77b4')
        import matplotlib.ticker as mticker
        ax_sp.yaxis.set_major_locator(mticker.MultipleLocator(10))
        ax_sp.grid(True, linestyle='--', alpha=0.3)
        ax_sp.legend(fontsize=11, loc='upper left')

        # 加速度曲线
        ax_acc.plot(x, accel, color='#d62728', lw=1.5, alpha=0.9, zorder=5, label='Acceleration')
        ax_acc.axhline(0, color='#d62728', ls='--', lw=0.8, alpha=0.5)
        ax_acc.set_ylim(-7, 7)
        ax_acc.set_ylabel('Acceleration (m/s$^2$)', color='#d62728', fontsize=15)
        ax_acc.set_xlabel(xlabel, fontsize=15)
        ax_acc.tick_params(axis='y', labelcolor='#d62728')
        ax_acc.yaxis.set_major_locator(mticker.MultipleLocator(2))
        ax_acc.grid(True, linestyle='--', alpha=0.3)

        if self.x_mode == 'position':
            ax_sp.invert_xaxis(); ax_acc.invert_xaxis()

        # 标题
        cls = g['Class'].iloc[0] if 'Class' in g.columns else '?'
        lane_name = lane_seq_en(g)
        ax_sp.set_title(f'V{vid} ({cls}, {lane_name})', fontsize=16)

        # 右下角统计
        stats = (f'Speed: {speed.mean():.1f} ± {speed.std():.1f} km/h\n'
                 f'Accel: {accel.mean():.2f} ± {accel.std():.2f} m/s$^2$')
        ax_sp.text(0.98, 0.02, stats, transform=ax_sp.transAxes,
                   ha='right', va='bottom', fontsize=11,
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='gray', alpha=0.85))

        # 保存悬停数据
        self._hover_x = x
        self._hover_speed = speed
        self._hover_accel = accel
        self._hover_ax_sp = ax_sp
        self._hover_ax_acc = ax_acc
        self._hover_annotation = None
        self.canvas.mpl_connect('motion_notify_event', self._on_hover)

        self.canvas.draw()
        ml = '位置' if self.x_mode == 'position' else '时间'
        self.status.showMessage(f'V{vid} [{ml}] | {len(g)}帧 | 分段{len(self.segments)}段 | 鼠标悬停看数值')

    def _on_hover(self, event):
        """鼠标在曲线上移动时，图上弹出速度/加速度数值"""
        if event.inaxes is None or self._hover_x is None:
            if self._hover_annotation is not None:
                try: self._hover_annotation.remove()
                except Exception: pass
                self._hover_annotation = None
                self.canvas.draw_idle()
            return
        mx = event.xdata
        if mx is None: return
        idx = np.argmin(np.abs(self._hover_x - mx))
        x_val = self._hover_x[idx]
        sp_val = self._hover_speed[idx]
        acc_val = self._hover_accel[idx]
        ax = event.inaxes
        if self._hover_annotation is not None:
            try: self._hover_annotation.remove()
            except Exception: pass
        y_val = sp_val if ax == self._hover_ax_sp else acc_val
        label = f'{sp_val:.1f} km/h\n{acc_val:.2f} m/s^2'
        self._hover_annotation = ax.annotate(
            label, xy=(x_val, y_val), xytext=(15, 15), textcoords='offset points',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', edgecolor='gray', alpha=0.9),
            arrowprops=dict(arrowstyle='->', color='black', lw=1), zorder=20)
        self.canvas.draw_idle()
        ml = '位置' if self.x_mode == 'position' else '时间'
        unit = 'px' if self.x_mode == 'position' else 's'
        self.status.showMessage(f'{ml}={x_val:.1f}{unit} | 速度={sp_val:.1f}km/h | 加速度={acc_val:.2f}m/s^2 | 帧#{idx}')

    # ── 导出：曲线图 + 轨迹图合并成一张 PNG（上下排列，图内文字为英文）──
    @staticmethod
    def _agg_figure(w, h):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(w, h), dpi=EXPORT_FIG_DPI)
        FigureCanvasAgg(fig)
        return fig

    def _seg_on(self):
        """是否显示驾驶任务区段划分（右栏复选框，默认关闭）"""
        cb = getattr(self, 'chk_show_seg', None)
        return bool(cb.isChecked()) if cb is not None else False

    def _current_track(self):
        """当前车辆的数据（与屏上口径一致：去 NaN、龙潭剔飞天/镜像、去首尾）"""
        vid = self._current_vid()
        df = self._get_df()
        if vid is None or df is None:
            return None, None
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        g = g.dropna(subset=['acceleration(m/s²)', 'speed_smooth(km/h)']).reset_index(drop=True)
        g, mx = prepare_trajectory(g, self.seg_name)
        if len(g) < 5:
            return vid, None
        trim = self.spin_trim.value()
        if len(g) > 2 * trim + 5:
            g = g.iloc[trim: -trim].reset_index(drop=True)
        self._mirror_xmax = mx
        return vid, g

    def _export_curves(self, g, vid):
        """合并图上半：速度 + 加速度曲线（双纵轴，含分段底色/名称、图例、统计框）"""
        import matplotlib.ticker as mticker
        fig = self._agg_figure(EXPORT_FIG_W, 8.0)
        ax = fig.add_subplot(111)
        ax2 = ax.twinx()
        if self.x_mode == 'position':
            x = g['x-axis position(pix)'].values
            xlabel = 'Road position (px)'
        else:
            x = g['Time(s)'].values
            xlabel = 'Time (s)'
        speed = g['speed_smooth(km/h)'].values
        accel = g['acceleration(m/s²)'].values

        # 分段底色（按开关；默认导出不再标注区段划分）
        if self._seg_on() and self.segments:
            for i, seg in enumerate(self.segments):
                verts = seg.get('vertices_pix', [])
                if not verts:
                    continue
                xs_v = [v[0] for v in verts]
                if self._mirror_xmax is not None:
                    xs_v = [self._mirror_xmax - v for v in xs_v]
                lo, hi = min(xs_v), max(xs_v)
                ax.axvspan(lo, hi, alpha=0.25, color=SEG_COLORS[i % len(SEG_COLORS)], zorder=0)

        # 速度（左轴）
        ax.plot(x, speed, color='#1f77b4', lw=2.0, zorder=5, label='Speed')
        ax.set_ylim(20, 100)
        ax.set_ylabel('Speed (km/h)', color='#1f77b4', fontsize=F_LABEL)
        ax.tick_params(axis='y', labelcolor='#1f77b4', labelsize=F_TICK)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
        ax.grid(True, linestyle='--', alpha=0.3)

        # 加速度（右轴）
        ax2.plot(x, accel, color='#d62728', lw=1.4, alpha=.9, zorder=5, label='Acceleration')
        ax2.axhline(0, color='#d62728', ls='--', lw=0.8, alpha=0.5)
        ax2.set_ylim(-7, 7)
        ax2.set_ylabel('Acceleration (m/s$^2$)', color='#d62728', fontsize=F_LABEL)
        ax2.tick_params(axis='y', labelcolor='#d62728', labelsize=F_TICK)
        ax2.yaxis.set_major_locator(mticker.MultipleLocator(2))

        if self.x_mode == 'position':
            ax.invert_xaxis()
        ax.set_xlabel(xlabel, fontsize=F_LABEL)
        ax.tick_params(axis='x', labelsize=F_TICK)

        cls = g['Class'].iloc[0] if 'Class' in g.columns else '?'
        ax.set_title(f'{self.seg_name} · V{vid} ({cls}, {lane_seq_en(g)})', fontsize=F_LABEL)

        from matplotlib.patches import Patch
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        if self._seg_on() and self.segments:
            for i, seg in enumerate(self.segments):
                h1.append(Patch(facecolor=SEG_COLORS[i % len(SEG_COLORS)],
                                alpha=.55, edgecolor='orangered'))
                l1.append(seg_en(seg['name']))
        ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=F_LEGEND,
                  ncol=(2 if (self._seg_on() and self.segments) else 1),
                  framealpha=.92, borderpad=.4, columnspacing=1.2).set_zorder(20)

        stats = (f'Speed: {speed.mean():.1f} ± {speed.std():.1f} km/h\n'
                 f'Accel: {accel.mean():.2f} ± {accel.std():.2f} m/s$^2$')
        ax.text(0.985, 0.97, stats, transform=ax.transAxes, ha='right', va='top',
                fontsize=F_LEGEND, zorder=21,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                          edgecolor='0.6', alpha=.92))
        fig.tight_layout()
        return fig

    def _export_trajectory(self, g, vid):
        """合并图下半：俯视轨迹图（分段多边形 + 起点/终点 + 速度着色 + 色标）"""
        from matplotlib.patches import Polygon as MplPolygon
        from PIL import Image as PILImage

        img = PILImage.open(self._seg_img_path)
        img_w, img_h = img.size
        rot = self.spin_rotate.value()
        zoom = self.spin_zoom.value()
        img_rot = img.convert('RGB').rotate(-rot, expand=True) if rot != 0 else img.convert('RGB')
        xlim, ylim = img_rot.size

        fig = self._agg_figure(EXPORT_FIG_W, 7.0)
        ax = fig.add_subplot(111)
        ax.imshow(np.array(img_rot), alpha=BG_ALPHA)
        if zoom > 1.0:
            cx, cy = xlim / 2, ylim / 2
            ax.set_xlim(cx - xlim / (2 * zoom), cx + xlim / (2 * zoom))
            ax.set_ylim(cy + ylim / (2 * zoom), cy - ylim / (2 * zoom))
        else:
            ax.set_xlim(0, xlim)
            ax.set_ylim(ylim, 0)

        def tp(px, py):
            if rot == 0:
                return (px, py)
            cx2, cy2 = img_w / 2, img_h / 2
            dx, dy = px - cx2, py - cy2
            if rot == 90:
                return (cx2 + dy, cy2 - dx)
            elif rot == 180:
                return (cx2 - dx, cy2 - dy)
            elif rot == 270:
                return (cx2 - dy, cy2 + dx)
            return (px, py)

        for i, seg in enumerate(self.segments if self._seg_on() else []):
            verts = seg.get('vertices_pix', [])
            if len(verts) < 3:
                continue
            color = SEG_COLORS[i % len(SEG_COLORS)]
            if self._mirror_xmax is not None:
                verts = [(self._mirror_xmax - v[0], v[1]) for v in verts]
            vr = [tp(v[0], v[1]) for v in verts]
            ax.add_patch(MplPolygon(vr, closed=True, facecolor=color,
                                    edgecolor='orangered', alpha=0.4, linewidth=1.5))
            # 分段名放到色带上方、奇偶错层，避免窄带上文字互相压住
            xs_seg = [v[0] for v in vr]
            ys_seg = [v[1] for v in vr]
            cx_v = (min(xs_seg) + max(xs_seg)) / 2
            top_y = min(ys_seg)
            base = top_y - 0.035 * ylim
            ty = base - (0 if i % 2 == 0 else 0.045 * ylim)
            ax.annotate(seg_en(seg['name']), xy=(cx_v, top_y), xytext=(cx_v, ty),
                        ha='center', va='bottom', fontsize=F_LEGEND,
                        bbox=dict(boxstyle='round,pad=0.18', facecolor=color,
                                  edgecolor='gray', alpha=0.95),
                        arrowprops=dict(arrowstyle='-', color='gray', lw=.7),
                        zorder=15)

        xs = g['x-axis position(pix)'].values
        ys = g['y-axis position(pix)'].values
        pts = np.array([tp(xs[i], ys[i]) for i in range(len(xs))])
        if len(pts) > 1:
            draw_trajectory_line(ax, pts)
            add_direction_arrows(ax, pts)
            ax.scatter([pts[0, 0]], [pts[0, 1]], marker='o', c='lime', s=110,
                       edgecolors='black', linewidths=1.5, zorder=12, label='Start')
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], marker='s', c='red', s=110,
                       edgecolors='black', linewidths=1.5, zorder=12, label='End')

        ax.set_xlabel('Road position (px)', fontsize=F_LABEL)
        ax.tick_params(axis='x', labelsize=F_TICK)
        ax.set_yticks([])          # 图像纵向像素没有物理意义，去掉刻度更干净
        ax.set_title(f'Trajectory of V{vid} over the merging area', fontsize=F_LABEL)
        ax.legend(loc='upper right', fontsize=F_LEGEND, framealpha=.9)
        fig.tight_layout()
        return fig

    def _export_combined(self, g, vid):
        """曲线图和轨迹图上下拼成一张 PNG：曲线在上、轨迹在下。"""
        from io import BytesIO
        from PIL import Image as PILImage

        figures, images = [], []

        def render(fig):
            buf = BytesIO()
            # 不用 bbox='tight'：画布固定为 1950 px 宽，字号比例才和论文插图一致
            fig.savefig(buf, format='png', dpi=EXPORT_FIG_DPI,
                        facecolor='white')
            buf.seek(0)
            return PILImage.open(buf).convert('RGB')

        curves = self._export_curves(g, vid)
        if curves is not None:
            figures.append(curves)
            images.append(render(curves))

        if self._seg_img_path and os.path.exists(self._seg_img_path):
            traj = self._export_trajectory(g, vid)
            if traj is not None:
                figures.append(traj)
                images.append(render(traj))

        if not images:
            return None

        w = max(im.width for im in images)
        gap = 24
        h = sum(im.height for im in images) + gap * (len(images) - 1)
        out = PILImage.new('RGB', (w, h), 'white')
        y = 0
        for im in images:
            out.paste(im, ((w - im.width) // 2, y))
            y += im.height + gap
        for fig in figures:
            fig.clear()
        return out

    def _save_png(self):
        if not self.seg_name or self._current_vid() is None:
            QMessageBox.information(self, '提示', '请先选片段和车辆'); return
        vid, g = self._current_track()
        if g is None:
            QMessageBox.information(self, '提示', '该车数据不足，无法导出'); return
        ml = '位置' if self.x_mode == 'position' else '时间'
        default_dir = os.path.join(self.data_root, '曲线输出')
        os.makedirs(default_dir, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, '保存图片',
            os.path.join(default_dir, f'{self.seg_name}_V{vid}_{ml}_曲线与轨迹.png'),
            'PNG (*.png)')
        if not path:
            return
        img = self._export_combined(g, vid)
        if img is None:
            QMessageBox.information(self, '提示', '没有可导出的图像'); return
        # 写入 DPI 元数据：Word 里按 14.65 cm 原生插入，不会再被放大
        img.save(path, 'PNG', dpi=(EXPORT_META_DPI, EXPORT_META_DPI))
        QMessageBox.information(self, '完成', f'已保存合并图：\n{path}')


def main():
    app = QApplication(sys.argv)
    win = CurveWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
